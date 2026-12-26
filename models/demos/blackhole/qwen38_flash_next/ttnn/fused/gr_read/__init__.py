# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gr_read``: the TP_SIZE gated-residual read as three compute programs around the chain's two collectives.

``stats`` -> all_gather -> ``normalize_down`` -> all_gather_async -> ``low_rank_gate`` repeat the LLK sequence of
``Qwen38TTNNGatedResidual._read_composed`` on the same tiles, so the output is bitwise equal to the chain. Rows 1..32:
the residual ``[1, 4, rows, LOCAL_HIDDEN]`` is four branch row-blocks of one row tile each. The builders take device tensors
only, so one chip can run the four device slices in turn with host gathers between them.
"""

from __future__ import annotations

import os
import struct

import ttnn

from ...contracts import TP_SIZE
from .. import gr_stamps
from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "gr_read"
TP_AXIS = 1
BRANCHES = 4
HIDDEN = 2560
LOCAL_HIDDEN = HIDDEN // TP_SIZE  # per device
FLAT_WIDTH = BRANCHES * LOCAL_HIDDEN  # per device
RANK = 320
PARTIAL_WIDTH = 384
TILE = fp.TILE
HIDDEN_TILES = LOCAL_HIDDEN // TILE  # per device: 20 at TP=4
FLAT_TILES = FLAT_WIDTH // TILE  # per device: 80 at TP=4
ROW_BATCH = 4 if HIDDEN_TILES % 4 == 0 else 2  # tiles per reader/writer/multiply batch of a hidden row
GATE_WIDTH = 5  # gate cores per row of the merged gate rectangle
GATE_HEIGHT = HIDDEN_TILES // GATE_WIDTH
PARTIAL_TILES = PARTIAL_WIDTH // TILE  # 12
INJECT_TILE = RANK // TILE  # 10: the inject columns 320-323 sit in this partial tile
STATS_TILES = TP_SIZE  # gathered stats tiles per branch row-block
LOW_RANK_CORES = 4
LOW_RANK_TILES_PER_CORE = PARTIAL_TILES // LOW_RANK_CORES  # 3
EPS = 1e-6
BF16, FP32 = ttnn.bfloat16, ttnn.float32
TILE_BF16, TILE_FP32 = fp.TILE_BYTES[BF16], fp.TILE_BYTES[FP32]
READER = fp.kernel_source(NAME, "reader.cpp")
WRITER = fp.kernel_source(NAME, "writer.cpp")
STATS = fp.kernel_source(NAME, "stats_compute.cpp")
NORM = fp.kernel_source(NAME, "norm_compute.cpp")
DOWN = fp.kernel_source(NAME, "down_compute.cpp")
LOWRANK = fp.kernel_source(NAME, "lowrank_compute.cpp")
GATE = fp.kernel_source(NAME, "gate_compute.cpp")
MCAST_WRITER = fp.kernel_source(NAME, "mcast_writer.cpp")
MCAST_READER = fp.kernel_source(NAME, "mcast_reader.cpp")
NOC_PROBE = fp.kernel_source(NAME, "noc_probe.cpp")
_NOC_MAPS: dict[int, dict[tuple[int, int], tuple[int, int]]] = {}
NONE_CB = 0xFF
# The chain's DRAM-sharded linears spill the fp32 partial to a CB between K blocks (8 tiles for down+inject, 6 for up)
# and reload it through SrcA, which rounds it; the kernels reproduce that to stay bitwise.
DOWN_SPILL, UP_SPILL = 8, 6
CONST_SCALER, CONST_COL_SCALAR, CONST_ZERO = 1, 2, 3


# QWEN38_GR_ROW0 (default 1; 0 = whole tiles), one-row reads and writes on the 4-chip line only: only row 0 of each
# tile moves (kernels/gr_rows.h): gr_recip_last's norm cores read row 0 of the residual, gamma and gathered-stats
# tiles, its transports carry row-0 pieces, low_rank_gate reads row 0 of the gathered partials, runs its SFPU ops on faces 0-1 and zeroes
# rows 1-31 of the block and injection it writes, and gr_write reads row 0 and zeroes rows 1-31 of its output.
ROW0_ENV = "QWEN38_GR_ROW0"
# 1: gr_recip_last's front too (measured slower: its row-0 reads and fabric pieces); default 0 = whole-tile front
ROW0_FRONT_ENV = "QWEN38_GR_ROW0_FRONT"
UP_BATCH_ENV = "QWEN38_GR_UP_BATCH"  # 1 (default): the gate cores' 48 up weight tiles under one read barrier
SFPU_ROWS_ENV = "QWEN38_GR_SFPU_ROWS"  # 4 (default): the row-0 SFPU ops on rows 0-3 of faces 0-1 only; 16: whole faces
# QWEN38_GR_READ_BATCH (default 1): the small activation streams (gathered partials here, the residual and gamma rows
# in gr_recip_last's front) read under one barrier per stream instead of one per 4 tiles (latency-bound reads)
READ_BATCH_ENV = "QWEN38_GR_READ_BATCH"


def read_batch_on() -> bool:
    return os.environ.get(READ_BATCH_ENV, "1") == "1"


def row0_on(rows: int, front: bool = False) -> bool:
    on = TP_SIZE == 4 and rows == 1 and os.environ.get(ROW0_ENV, "1") == "1"
    return on and (not front or os.environ.get(ROW0_FRONT_ENV, "") == "1")


# The MTP verify names the rows of its 32-row tile that carry data (``valid_rows``): up to ROWS_MAX of them take the
# row forms (faces 0 and 1 of the tile).
ROWS_MAX = TILE // 2


def row_forms_on(rows: int, valid_rows: int | None = None) -> bool:
    """The row forms for a ``rows``-row tensor, or for its explicit ``valid_rows``."""

    if valid_rows is None:
        return row0_on(rows)
    return TP_SIZE == 4 and os.environ.get(ROW0_ENV, "1") == "1" and 1 <= valid_rows <= ROWS_MAX


def rows_defines(rows: int) -> list[tuple[str, str]]:
    """kernels/gr_rows.h's valid row count (the kernels default to one row)."""

    return [] if rows == 1 else [("GR_ROWS", str(rows))]


def sfpu_iter_defines(rows: int = 1) -> list[tuple[str, str]]:
    """The SFPU iteration count per face for ``rows`` valid rows (one iteration covers 4 rows x 8 columns)."""

    if os.environ.get(SFPU_ROWS_ENV, "4") != "4":
        return []
    return [("GR_SFPU_ITER", str(2 * -(-rows // 4)))]


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


AVG_SCALER_BITS = _bits(1.0 / HIDDEN)  # 1/2560 = 0x39CCCCCD; truncated to the bf16 scaler 0x39CC like the chain's


def avg_scaler(mode: str = "chain") -> tuple[int, object]:
    """(bits handed to the reader's reduce-scaler generator, scaler CB dtype) for 1/HIDDEN: the chain's bf16 scaler,
    the only mode this build keeps."""

    if mode != "chain":
        raise ValueError(f"scaler mode must be 'chain', got {mode!r}")
    return AVG_SCALER_BITS, BF16


def residual_rows(residual) -> int:
    shape, padded = tuple(residual.shape), tuple(residual.padded_shape)
    if len(shape) != 4 or shape[:2] != (1, BRANCHES) or shape[3] != LOCAL_HIDDEN or padded[2] != TILE:
        raise ValueError(
            f"GR residual must be [1, {BRANCHES}, 1..{TILE}, {LOCAL_HIDDEN}] padded to one row tile, got {shape}"
        )
    if residual.layout != ttnn.TILE_LAYOUT or residual.dtype != BF16:
        raise ValueError("GR residual must be TILE bfloat16")
    return shape[2]


def _expect(tensor, shape: tuple[int, ...], dtype, label: str) -> None:
    if tuple(tensor.shape) != shape or tensor.dtype != dtype or tensor.layout != ttnn.TILE_LAYOUT:
        raise ValueError(
            f"{label} must be TILE {dtype} {shape}, got {tensor.layout} {tensor.dtype} {tuple(tensor.shape)}"
        )


WEIGHT_DTYPES = (BF16, ttnn.bfloat8_b)  # the GR matmul weights' storage (ttnn/gr.py weight_dtype)


def _expect_weight(tensor, shape: tuple[int, ...], label: str) -> None:
    if tuple(tensor.shape) != shape or tensor.dtype not in WEIGHT_DTYPES or tensor.layout != ttnn.TILE_LAYOUT:
        raise ValueError(
            f"{label} must be TILE bf16 or bfloat8_b {shape}, got {tensor.layout} {tensor.dtype} {tuple(tensor.shape)}"
        )


def _weight_cb(index: int, tensor, pages: int, cores) -> "ttnn.CBDescriptor":
    """A CB holding ``pages`` tiles of a GR matmul weight in its storage format (bf16 or bfloat8_b)."""

    return fp.cb_descriptor(index, tensor.dtype, fp.TILE_BYTES[tensor.dtype], pages, cores)


def _tiles_wide(tensor) -> int:
    return tensor.padded_shape[-1] // TILE


def _stream(tensor, outer: int, inner: int, first: int, inner_stride: int, outer_stride: int, batch: int) -> list[int]:
    if (outer * inner) % batch:
        raise ValueError(f"stream of {outer * inner} tiles is not a multiple of batch {batch}")
    return [tensor.buffer_address(), outer, inner, first, inner_stride, outer_stride, batch]


def _reader(cores, streams, consts, runtime, gate=None, source=None, defines=()):
    """streams: [(tensor, cb)]; consts: [(kind, cb)]; runtime: per core -> (stream args lists, const bits list);
    ``gate`` = (stream index, program semaphore id, count): that stream is read once the semaphore reached the count
    (a producer of the same program signals that its pages are complete), then the semaphore is reset."""

    compile_args = [len(streams), *[cb for _, cb in streams], *[0] * (4 - len(streams)), len(consts)]
    for kind, cb in consts:
        compile_args += [kind, cb]
    compile_args += [0, 0] * (3 - len(consts))
    compile_args += list(gate) if gate is not None else [NONE_CB, 0, 0]
    for slot in range(4):  # the kernel defines four accessor sets; unused slots repeat the first tensor's
        compile_args += fp.accessor_args(streams[min(slot, len(streams) - 1)][0])
    return fp.reader_kernel(
        source or READER,
        cores,
        compile_args,
        [(core, [a for args in stream_args for a in args] + list(bits)) for core, (stream_args, bits) in runtime],
        defines=defines,
    )


def _writer(cores, streams, runtime, source=None, defines=()):
    """streams: [(tensor, cb)]; runtime: per core -> list of (count, first, stride, batch) per stream."""

    compile_args = [len(streams), *[cb for _, cb in streams], *[0] * (3 - len(streams))]
    for slot in range(3):
        compile_args += fp.accessor_args(streams[min(slot, len(streams) - 1)][0])
    return fp.writer_kernel(
        source or WRITER,
        cores,
        compile_args,
        [
            (
                core,
                [
                    a
                    for (tensor, _), (count, first, stride, batch) in zip(streams, per_stream)
                    for a in (tensor.buffer_address(), count, first, stride, batch)
                ],
            )
            for core, per_stream in runtime
        ],
        defines=defines,
    )


def stats(residual):
    """Stage 1: the per-branch sum of squares over the local hidden -> ``[1, 4, rows, 32]`` bf16 (one tile per branch)."""

    rows = residual_rows(residual)
    mesh = residual.device()
    out = fp.allocate((1, BRANCHES, rows, TILE), BF16, ttnn.TILE_LAYOUT, mesh)
    work = fp.split_work(BRANCHES, mesh)
    cores = fp.core_set(work)
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, HIDDEN_TILES, cores),
        fp.cb_descriptor(1, FP32, TILE_FP32, 1, cores),
        fp.cb_descriptor(2, FP32, TILE_FP32, HIDDEN_TILES, cores),
        fp.cb_descriptor(16, BF16, TILE_BF16, 1, cores),
    ]
    reader = _reader(
        cores,
        [(residual, 0)],
        [(CONST_SCALER, 1)],
        [
            (w.core, ([_stream(residual, 1, HIDDEN_TILES, w.start * HIDDEN_TILES, 1, 0, ROW_BATCH)], [_bits(1.0)]))
            for w in work
        ],
    )
    compute = fp.compute_kernel(STATS, cores, [HIDDEN_TILES], fp32_dest=True)
    writer = _writer(cores, [(out, 16)], [(w.core, [(1, w.start, 1, 1)]) for w in work])
    meta = fp.program_meta(
        NAME,
        "stats",
        outputs=((out, 3),),
    )
    return fp.run_program([residual, out], fp.program_descriptor([reader, compute, writer], cbs=cbs), meta=meta)


class NocMapMismatch(RuntimeError):
    """The devices map logical cores to different NoC coordinates; one replicated descriptor cannot multicast."""


def noc_map(mesh) -> dict[tuple[int, int], tuple[int, int]]:
    """Logical compute core -> NoC-0 coordinates, read once per mesh by a probe program (Python has no such binding).

    Every device runs the probe; the maps must agree."""

    key = id(mesh)
    if key not in _NOC_MAPS:
        grid = mesh.compute_with_storage_grid_size()
        cores = [ttnn.CoreCoord(x, y) for x in range(grid.x) for y in range(grid.y)]
        out = fp.allocate((1, 1, TILE, TILE * len(cores)), ttnn.uint32, ttnn.TILE_LAYOUT, mesh)
        core_set = _core_set(cores)
        probe = fp.writer_kernel(
            NOC_PROBE, core_set, fp.accessor_args(out), [(c, [out.buffer_address(), i]) for i, c in enumerate(cores)]
        )
        fp.run_program(
            [out, out],
            fp.program_descriptor(
                [probe], cbs=[fp.cb_descriptor(0, ttnn.uint32, fp.TILE_BYTES[ttnn.uint32], 1, core_set)]
            ),
        )
        maps = []
        for shard in ttnn.get_device_tensors(out):  # one probe tile per device of the mesh
            words = ttnn.to_torch(shard).reshape(TILE, len(cores), TILE)[0]  # row 0 of each tile: words 0..3
            maps.append({(c.x, c.y): (int(words[i, 0]), int(words[i, 1])) for i, c in enumerate(cores)})
        ttnn.deallocate(out)
        if any(m != maps[0] for m in maps[1:]):
            raise NocMapMismatch(f"logical-to-NoC maps differ across the {len(maps)} devices of the mesh")
        _NOC_MAPS[key] = maps[0]
    return _NOC_MAPS[key]


def _rectangle(mesh, width: int, height: int, *, rows_above: int, y0: int = 0):
    """Consumers on the logical rectangle [0, width) x [y0, y0 + height) and producers on row ``y0 + height``
    (x < rows_above)."""

    grid = mesh.compute_with_storage_grid_size()
    if grid.x < max(width, rows_above) or grid.y < y0 + height + 1:
        raise RuntimeError(
            f"compute grid {grid.x}x{grid.y} cannot hold {width}x{height} consumers and {rows_above} producers "
            f"from row {y0}"
        )
    consumers = [ttnn.CoreCoord(x, y) for x in range(width) for y in range(y0, y0 + height)]
    producers = [ttnn.CoreCoord(x, y0 + height) for x in range(rows_above)]
    noc = noc_map(mesh)
    xs = sorted({noc[(c.x, c.y)][0] for c in consumers})
    ys = sorted({noc[(c.x, c.y)][1] for c in consumers})
    if xs != list(range(xs[0], xs[0] + width)) or ys != list(range(ys[0], ys[0] + height)):
        raise RuntimeError(f"consumer cores are not a contiguous NoC rectangle: x {xs} y {ys}")
    return consumers, producers, (xs[0], ys[0], xs[-1], ys[-1])


def _core_set(cores) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _mcast_writer(
    cores, runtime, *, src_cb, dst_cb, tiles, tiles_tensor=None, extra=None, sem=0, source=None, defines=()
):
    """runtime: per core -> (dst tile offset, rect, (first, stride) for the tiles tensor, (count, first, stride, batch) extra)."""

    extra_tensor, extra_cb = extra if extra is not None else (tiles_tensor, NONE_CB)
    accessor_tensor = tiles_tensor if tiles_tensor is not None else extra_tensor
    compile_args = [src_cb, dst_cb, tiles, 1 if tiles_tensor is not None else 0, extra_cb, sem]
    compile_args += fp.accessor_args(accessor_tensor) + fp.accessor_args(extra_tensor)
    args = []
    for core, (offset, rect, tiles_args, extra_args) in runtime:
        first, stride = tiles_args
        count, efirst, estride, batch = extra_args
        args.append(
            (
                core,
                [
                    offset,
                    *rect,
                    tiles_tensor.buffer_address() if tiles_tensor is not None else 0,
                    first,
                    stride,
                    extra_tensor.buffer_address() if extra is not None else 0,
                    count,
                    efirst,
                    estride,
                    batch,
                ],
            )
        )
    return fp.writer_kernel(source or MCAST_WRITER, cores, compile_args, args, defines=defines)


def _mcast_reader(
    cores, streams, runtime, *, recv_cb, recv_tiles, senders, zero_cb=NONE_CB, sem=0, source=None, defines=()
):
    """streams: [(tensor, cb)] (<= 2, each CB holds its whole stream); runtime: per core -> stream arg lists."""

    compile_args = [
        recv_cb,
        recv_tiles,
        senders,
        sem,
        len(streams),
        *[cb for _, cb in streams],
        *[0] * (2 - len(streams)),
        zero_cb,
    ]
    for slot in range(2):
        compile_args += fp.accessor_args(streams[min(slot, len(streams) - 1)][0])
    return fp.reader_kernel(
        source or MCAST_READER,
        cores,
        compile_args,
        [(core, [a for args in stream_args for a in args]) for core, stream_args in runtime],
        defines=defines,
    )


def normalize_down(residual, gathered_stats, norm_scale, down_inject):
    """Stages 2a+2b as one program: the four norm cores multicast the normalized row into the twelve matmul cores'
    CB (and write it for stage 3) while those cores prefetch their weight column."""

    rows = residual_rows(residual)
    _expect(gathered_stats, (1, BRANCHES, rows, TILE * STATS_TILES), BF16, "GR gathered stats")
    _expect(norm_scale, (1, BRANCHES, TILE, LOCAL_HIDDEN), FP32, "GR norm_scale rows")
    _expect_weight(down_inject, (1, 1, FLAT_WIDTH, PARTIAL_WIDTH), "GR down_inject")
    mesh = residual.device()
    normalized = fp.allocate((1, 1, rows, FLAT_WIDTH), BF16, ttnn.TILE_LAYOUT, mesh)
    partial = fp.allocate((1, 1, rows, PARTIAL_WIDTH), FP32, ttnn.TILE_LAYOUT, mesh)
    n_tiles = _tiles_wide(down_inject)
    workers, producers, rect = _rectangle(mesh, 6, 2, rows_above=BRANCHES)
    w_set, p_set, all_set = _core_set(workers), _core_set(producers), _core_set(workers + producers)
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, HIDDEN_TILES, p_set),
        fp.cb_descriptor(1, BF16, TILE_BF16, STATS_TILES, p_set),
        fp.cb_descriptor(2, BF16, TILE_BF16, 1, p_set),
        fp.cb_descriptor(3, BF16, TILE_BF16, 1, p_set),
        fp.cb_descriptor(4, FP32, TILE_FP32, HIDDEN_TILES, p_set),
        fp.cb_descriptor(5, FP32, TILE_FP32, 1, p_set),
        fp.cb_descriptor(6, FP32, TILE_FP32, 1, p_set),
        fp.cb_descriptor(7, BF16, TILE_BF16, HIDDEN_TILES, p_set),
        fp.cb_descriptor(16, BF16, TILE_BF16, HIDDEN_TILES, p_set),
        fp.cb_descriptor(8, BF16, TILE_BF16, FLAT_TILES, all_set),
        _weight_cb(9, down_inject, FLAT_TILES, w_set),
        fp.cb_descriptor(10, FP32, TILE_FP32, 1, w_set),
        fp.cb_descriptor(17, FP32, TILE_FP32, 1, w_set),
    ]
    reader = _reader(
        p_set,
        [(gathered_stats, 1), (residual, 0), (norm_scale, 4)],
        [(CONST_SCALER, 2), (CONST_COL_SCALAR, 3)],
        [
            (
                core,
                (
                    [
                        _stream(gathered_stats, 1, STATS_TILES, b * STATS_TILES, 1, 0, STATS_TILES),
                        _stream(residual, 1, HIDDEN_TILES, b * HIDDEN_TILES, 1, 0, ROW_BATCH),
                        _stream(norm_scale, 1, HIDDEN_TILES, b * HIDDEN_TILES, 1, 0, ROW_BATCH),
                    ],
                    [AVG_SCALER_BITS, _bits(EPS)],
                ),
            )
            for b, core in enumerate(producers)
        ],
    )
    norm = fp.compute_kernel(
        NORM, p_set, [HIDDEN_TILES, STATS_TILES, ROW_BATCH, 16], fp32_dest=True, unpack_to_dest_fp32=(4, 7)
    )
    sender = _mcast_writer(
        p_set,
        [(core, (b * HIDDEN_TILES, rect, (b * HIDDEN_TILES, 1), (0, 0, 1, 1))) for b, core in enumerate(producers)],
        src_cb=16,
        dst_cb=8,
        tiles=HIDDEN_TILES,
        tiles_tensor=normalized,
    )
    receiver = _mcast_reader(
        w_set,
        [(down_inject, 9)],
        [(core, [_stream(down_inject, 1, FLAT_TILES, w, n_tiles, 0, 8)]) for w, core in enumerate(workers)],
        recv_cb=8,
        recv_tiles=FLAT_TILES,
        senders=BRANCHES,
    )
    down = fp.compute_kernel(DOWN, w_set, [FLAT_TILES, 8, 8, 9, 17, DOWN_SPILL, 10], fp32_dest=True)
    writer = _writer(w_set, [(partial, 17)], [(core, [(1, w, 1, 1)]) for w, core in enumerate(workers)])
    meta = fp.program_meta(
        NAME,
        "normalize_down",
        outputs=((normalized, 3),),  # the partial is a partial sum the caller hands to its gather
    )
    fp.run_program(
        [residual, gathered_stats, norm_scale, down_inject, normalized, partial],
        fp.program_descriptor(
            [reader, norm, sender, receiver, down, writer], cbs=cbs, semaphores=[fp.semaphore_descriptor(0, all_set)]
        ),
        meta=meta,
    )
    return normalized, partial


def low_rank_gate(
    gathered_partials, normalized, up, *, fast: bool = False, valid_rows: int | None = None, out_rows: int | None = None
):
    """Stages 3a+3b as one program: the four row cores multicast the low-rank row into the gate cores' CB
    while those cores prefetch their weight columns and normalized tiles; the injection tile comes from row core 3.

    ``fast`` (the COMPONENT-class read, ``gr_recip_last``): the up matmul at HiFi2 without the chain's mid-K spill.
    ``out_rows`` (rows <= 16 only, ``gate3``): the live-row form returns the 32-row tiles with the dead rows zero."""

    if not fast and _low_rank_rows(gathered_partials, normalized) <= 16:  # gate3.py: bit-identical valid rows
        from . import gate3

        return gate3.low_rank_gate3(gathered_partials, normalized, up, out_rows=out_rows)
    mesh = gathered_partials.device()
    rows = _low_rank_rows(gathered_partials, normalized)
    block = fp.allocate((1, 1, rows, LOCAL_HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh)
    injection = fp.allocate((1, 1, rows, BRANCHES), BF16, ttnn.TILE_LAYOUT, mesh)
    kernels, cbs, all_set, _lowrank, _gates = low_rank_gate_parts(
        gathered_partials, normalized, up, block, injection, fast=fast, valid_rows=valid_rows
    )
    meta = fp.program_meta(
        NAME,
        "low_rank_gate",
        outputs=((block, 3), (injection, None)),
    )
    fp.run_program(
        [gathered_partials, normalized, up, block, injection],
        fp.program_descriptor(
            *gr_stamps.instrument(mesh, "read_b", kernels, cbs, all_set),
            semaphores=[fp.semaphore_descriptor(0, all_set)],
        ),
        meta=meta,
    )
    return block, injection


def _low_rank_rows(gathered_partials, normalized) -> int:
    shape = tuple(gathered_partials.shape)
    # the packed form of gr_recip_last (QWEN38_GR_PACK_PARTIALS): row-major [1, 1, 4 * links, tiles / links * 32 * v]
    # for v valid rows; the rows are the normalized rows'
    packed_links = shape[2] // TP_SIZE if gathered_partials.layout == ttnn.ROW_MAJOR_LAYOUT else 0
    if packed_links:
        width = PARTIAL_TILES // packed_links * TILE
        if (
            shape[:3] != (1, 1, TP_SIZE * packed_links)
            or shape[3] % width
            or not 1 <= shape[3] // width <= ROWS_MAX
            or gathered_partials.dtype != FP32
        ):
            raise ValueError(
                f"GR packed partials must be fp32 row-major [1, 1, 4 * links, 384 / links * v], got {shape}"
            )
        rows = int(normalized.shape[2])
    elif len(shape) != 4 or shape[:2] != (TP_SIZE, 1) or shape[3] != PARTIAL_WIDTH or gathered_partials.dtype != FP32:
        raise ValueError(f"GR gathered partials must be fp32 [{TP_SIZE}, 1, rows, {PARTIAL_WIDTH}], got {shape}")
    else:
        rows = shape[2]
    return rows


def low_rank_gate_parts(
    gathered_partials,
    normalized,
    up,
    block,
    injection,
    *,
    fast,
    y0=0,
    partials_gate=None,
    normalized_gate=None,
    mcast_sem=0,
    valid_rows=None,
):
    """low_rank_gate's kernels and CBs on the GATE_WIDTH x GATE_HEIGHT gate rectangle from row ``y0`` and the low-rank
    row under it: ``(kernels, cbs, all cores, low-rank cores, gate cores)``. ``valid_rows``: the rows that carry data (default all).
    Inside another program: ``partials_gate`` = (semaphore id, count) the low-rank cores' partials read waits for;
    ``normalized_gate`` = (semaphore id, count) the gate cores' normalized and up weight reads wait for; ``mcast_sem`` =
    the low-rank row multicast's semaphore id."""

    shape = tuple(gathered_partials.shape)
    packed_links = shape[2] // TP_SIZE if gathered_partials.layout == ttnn.ROW_MAJOR_LAYOUT else 0
    rows = _low_rank_rows(gathered_partials, normalized)
    valid = rows if valid_rows is None else valid_rows
    _expect(normalized, (1, 1, rows, FLAT_WIDTH), BF16, "GR normalized row")
    _expect_weight(up, (1, 1, PARTIAL_WIDTH, FLAT_WIDTH), "GR up")
    mesh = gathered_partials.device()
    t = LOW_RANK_TILES_PER_CORE
    n_producers = PARTIAL_TILES // t
    partials_batch = t * TP_SIZE if read_batch_on() else TP_SIZE
    inject_core, inject_local = divmod(INJECT_TILE, t)
    n_tiles = _tiles_wide(up)
    # GATE_WIDTH wide (5 x 4 at TP4, 5 x 2 at TP8), not 10 wide: a multicast needs one NoC rectangle and the harvested
    # p150's contiguous virtual column span is 7 wide; the runtime args depend only on the consumers' order (x-major).
    workers, producers, rect = _rectangle(mesh, GATE_WIDTH, GATE_HEIGHT, rows_above=n_producers, y0=y0)
    up_batch = BRANCHES * PARTIAL_TILES if os.environ.get(UP_BATCH_ENV, "1") == "1" else PARTIAL_TILES
    plain = [c for i, c in enumerate(producers) if i != inject_core]
    inject = [producers[inject_core]]
    w_set, p_set, all_set = _core_set(workers), _core_set(producers), _core_set(workers + producers)
    plain_set, inject_set = _core_set(plain), _core_set(inject)
    cbs = [
        fp.cb_descriptor(0, FP32, TILE_FP32, t * TP_SIZE, p_set),
        fp.cb_descriptor(1, FP32, TILE_FP32, 1, p_set),
        fp.cb_descriptor(2, BF16, TILE_BF16, t, p_set),
        fp.cb_descriptor(16, BF16, TILE_BF16, t, p_set),
        fp.cb_descriptor(17, BF16, TILE_BF16, 1, inject_set),
        fp.cb_descriptor(8, BF16, TILE_BF16, PARTIAL_TILES, all_set),
        _weight_cb(9, up, BRANCHES * PARTIAL_TILES, w_set),
        fp.cb_descriptor(10, BF16, TILE_BF16, BRANCHES, w_set),
        fp.cb_descriptor(11, BF16, TILE_BF16, 1, w_set),
        fp.cb_descriptor(12, BF16, TILE_BF16, BRANCHES, w_set),
        fp.cb_descriptor(13, BF16, TILE_BF16, BRANCHES, w_set),
        fp.cb_descriptor(14, BF16, TILE_BF16, BRANCHES, w_set),
        fp.cb_descriptor(15, FP32, TILE_FP32, BRANCHES, w_set),
        fp.cb_descriptor(18, BF16, TILE_BF16, 1, w_set),
    ]
    reader = _reader(
        p_set,
        [(gathered_partials, 0)],
        [(CONST_ZERO, 1)],
        [
            (core, ([_stream(gathered_partials, t, TP_SIZE, c * t, PARTIAL_TILES, 1, partials_batch)], [0]))
            for c, core in enumerate(producers)
        ],
        gate=None if partials_gate is None else (0, *partials_gate),
    )
    computes = [
        fp.compute_kernel(LOWRANK, plain_set, [t, TP_SIZE, t, 16, 17], fp32_dest=True),
        fp.compute_kernel(LOWRANK, inject_set, [t, TP_SIZE, inject_local, 16, 17], fp32_dest=True),
    ]
    senders = [
        _mcast_writer(
            plain_set,
            [(core, (c * t, rect, (0, 1), (0, 0, 1, 1))) for c, core in enumerate(producers) if c != inject_core],
            src_cb=16,
            dst_cb=8,
            tiles=t,
            extra=(injection, NONE_CB),
            sem=mcast_sem,
        ),
        _mcast_writer(
            inject_set,
            [(producers[inject_core], (inject_core * t, rect, (0, 1), (1, 0, 1, 1)))],
            src_cb=16,
            dst_cb=8,
            tiles=t,
            extra=(injection, 17),
            sem=mcast_sem,
        ),
    ]
    receiver = _mcast_reader(
        w_set,
        [(normalized, 10), (up, 9)],
        [
            (
                core,
                [
                    _stream(normalized, 1, BRANCHES, j, HIDDEN_TILES, 0, BRANCHES),
                    _stream(up, BRANCHES, PARTIAL_TILES, j, n_tiles, HIDDEN_TILES, up_batch),
                ],
            )
            for j, core in enumerate(workers)
        ],
        recv_cb=8,
        recv_tiles=PARTIAL_TILES,
        senders=n_producers,
        zero_cb=11,
        sem=mcast_sem,
    )
    gate_k = fp.compute_kernel(
        GATE,
        w_set,
        [PARTIAL_TILES, BRANCHES, 8, 9, 10, 11, 12, 13, 14, 18, PARTIAL_TILES if fast else UP_SPILL, 15],
        fidelity=ttnn.MathFidelity.HiFi2 if fast else ttnn.MathFidelity.HiFi4,
        fp32_dest=True,
        unpack_to_dest_fp32=(10, 12, 13),
    )
    if normalized_gate is not None:
        receiver.defines = list(receiver.defines) + [
            ("GR_GATE_SEM", str(normalized_gate[0])),
            ("GR_GATE_COUNT", str(normalized_gate[1])),
        ]
    writer = _writer(w_set, [(block, 18)], [(core, [(1, j, 1, 1)]) for j, core in enumerate(workers)])
    if packed_links:
        reader.defines = list(reader.defines) + [
            ("GR_PACKED_RANK_TILES", str(PARTIAL_TILES)),
            ("GR_PACKED_LINKS", str(packed_links)),
        ]
    if fast and row_forms_on(rows, valid_rows):
        reader.defines = list(reader.defines) + [("GR_ROW0_STREAMS", "1")] + rows_defines(valid)
        for k in (writer, *senders):
            k.defines = list(k.defines) + [("GR_ZERO_OUT", "1")] + rows_defines(valid)
        for k in (*computes, gate_k):
            k.defines = list(k.defines) + [("GR_ROW0_SFPU", "1")] + sfpu_iter_defines(valid)
    elif packed_links and valid != 1:
        raise ValueError(f"packed partials of {valid} rows need the row forms")
    return [reader, *computes, *senders, receiver, gate_k, writer], cbs, all_set, producers, workers


def gr_read_fused(module, residual, *, read_front=None, fast=False, prefetch=None, live_rows: int | None = None):
    """The model-level read: the fused programs around the chain's two collectives; returns (block input, state).

    ``read_front(residual, gamma_rows, down_inject)``, if given, replaces everything before ``low_rank_gate`` and
    returns ``(normalized, gathered_partials)``. ``prefetch`` is ignored (gr_recip_last's merged read carries it).
    ``live_rows`` (the verify's k + 1 live rows of its 32-row residual
    tile; ``read_front`` forms and the gate v3 only) runs the programs with that many rows over the same tile pages
    (``read_front(..., live_rows=rows)``); the block and injection come back as the 32-row tiles with dead rows zero."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement
    from models.demos.blackhole.qwen38_flash_next.ttnn.gr import Qwen38TTNNGatedResidualState

    rows = residual_rows(residual)
    module.mesh_contract.validate_tensor(residual, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    out_rows = None
    if live_rows is not None and live_rows != rows:
        if read_front is None or not 2 <= live_rows <= 5 or live_rows > rows:
            raise ValueError(f"GR live rows {live_rows} need a read_front form, 2..5 rows, within the {rows}-row tile")
        out_rows, rows = rows, live_rows
    gamma_rows = module.weights.norm_scale_rows
    if gamma_rows is None:
        raise RuntimeError("the fused GR read needs weights.norm_scale_rows (gamma/4 repeated over the tile rows)")
    if read_front is not None:
        if out_rows is None:
            normalized, gathered_partials = read_front(residual, gamma_rows, module.weights.down_inject)
        else:
            normalized, gathered_partials = read_front(residual, gamma_rows, module.weights.down_inject, live_rows=rows)
    else:
        stats_local = stats(residual)
        gathered_stats = ttnn.all_gather(
            stats_local, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        ttnn.deallocate(stats_local)
        module.mesh_contract.validate_tensor(gathered_stats, placement=TensorPlacement.REPLICATED)
        normalized, partial = normalize_down(residual, gathered_stats, gamma_rows, module.weights.down_inject)
        ttnn.deallocate(gathered_stats)
        module._mark_partial(partial, (1, 1, rows, PARTIAL_WIDTH))
        if module.collective_topology != ttnn.Topology.Linear or module.tt_ccl is None:
            raise RuntimeError("GR partial gather requires the TP_SIZE Linear topology and the TT-CCL manager")
        gathered_partials = ttnn.experimental.all_gather_async(
            partial,
            persistent_output_buffer=None,
            dim=0,
            multi_device_global_semaphore=module.tt_ccl.get_and_cycle_ag_semaphore_handles(TP_AXIS),
            num_links=module.tt_ccl.get_num_links(TP_AXIS),
            cluster_axis=TP_AXIS,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=ttnn.Topology.Linear,
            barrier_semaphore=module.tt_ccl.get_and_cycle_barrier_semaphore_handle(TP_AXIS),
            chunks_per_sync=1,
            num_workers_per_link=1,
            num_buffers_per_channel=2,
        )
        ttnn.deallocate(partial)
    block, injection = low_rank_gate(gathered_partials, normalized, module.weights.up, fast=fast, out_rows=out_rows)
    ttnn.deallocate(gathered_partials)
    ttnn.deallocate(normalized)
    module.mesh_contract.validate_tensor(block, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    module.mesh_contract.validate_tensor(injection, placement=TensorPlacement.REPLICATED)
    return block, Qwen38TTNNGatedResidualState(residual=residual, injection=injection)


def gr_read_composed(module, residual):
    """The chain as written in ttnn/gr.py (the class method, whatever the instance resolved to)."""

    return type(module).read(module, residual)


register(
    FusedKernel(
        name=NAME,
        replaces="the GR read chain: FillPad, rms_norm_pre/post_all_gather, gamma multiply, down+inject linear, "
        "to_memory_config x2, fast_reduce_nc x2, typecast, slice, silu, up linear, sigmoid, gate multiply, "
        "2*sigmoid (18 programs per read, 96 reads per step; the two collectives stay)",
        tolerance=BITWISE,
        fused=gr_read_fused,
        composed=gr_read_composed,
        gate=None,  # needs the TP_SIZE collectives; checked by the single-chip four-slice replica and the model gate
    )
)
