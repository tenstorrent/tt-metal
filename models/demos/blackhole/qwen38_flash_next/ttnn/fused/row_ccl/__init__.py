# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``row_gather`` and ``row_reduce_scatter``: the decode body's TP4 collectives on one valid row, as one-core programs
with in-kernel fabric sends (``kernels/row_ccl.h`` states the protocol).

Both run on the hub core, gr_fold's link-0 transport core, so every in-kernel fabric sender of link 0 in the decode
body shares one core and never overlaps another in time. They move only the valid rows (1..ROWS_MAX) of each tile; the
padding rows of their outputs are not written. ``prepare`` creates each mesh's persistent slot buffer and counters,
sized for the most rows any caller resolved and shared by both collectives (the protocol counts calls, not kinds);
call it before any trace capture.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import ttnn

from .. import gr_fold
from .. import program as fp
from ..registry import COMPONENT, FusedKernel, register

NAME = "row_ccl"
TP_SIZE = gr_fold.TP_SIZE
TP_AXIS = gr_fold.TP_AXIS
HUB = gr_fold.TRANSPORT["partials"][0]
LINK = 0
BF16 = ttnn.bfloat16
FACE1_OFFSET = fp.FACE * fp.FACE * fp.ELEMENT_BYTES[BF16]  # face 1 starts after face 0's 16 x 16 values
ROWS_MAX = 4  # valid rows per tile (the MTP verify's k + 1)
SLICE_TILES = 20  # 640 columns: the hidden slice per device
SLOT_ALIGN = 64
SLOT_EXTRA = 64


def packed_tile_bytes(rows: int) -> int:
    """kernels/row_ccl.h: the rows of faces 0 and 1, each run padded to 64 bytes."""
    return 2 * (-(-rows * 32 // 64) * 64)


def slot_bytes(rows: int) -> int:
    return SLICE_TILES * packed_tile_bytes(rows)


def slot_stride(rows_max: int) -> int:
    """kernels/row_ccl.h: the persistent slots' pitch: ``rows_max`` packed rows plus SLOT_EXTRA bytes for every four rows
    (gr_span's injection partial, beside its ten rank tiles)."""
    return slot_bytes(rows_max) + SLOT_EXTRA * -(-rows_max // 4)


PACKED_TILE_BYTES = packed_tile_bytes(1)
SLOT_BYTES = slot_bytes(1)
GATHER_KERNEL = fp.kernel_source(NAME, "row_gather.cpp")
REDUCE_SCATTER_KERNEL = fp.kernel_source(NAME, "row_reduce_scatter.cpp")
SUM_KERNEL = fp.kernel_source(NAME, "row_sum_compute.cpp")
LINE_SUM_KERNEL = fp.kernel_source(NAME, "row_line_sum_compute.cpp")
SCORE_GATHER_KERNEL = fp.kernel_source(NAME, "score_gather.cpp")
SCORE_CHUNK = 1024  # block scores per gathered page (2 KB of bf16)
SCORE_RING_SLOTS = 8  # chunks in flight per RISC in the score gather
# two chunks per packet (4 KB: the 1D fabric payload is 4352 B) and the next chunks read while these send; 0: one
# chunk per packet after each batch read
SCORE_GATHER_PAIRED_ENV = "QWEN38_SCORE_GATHER_PAIRED"
CB_RING_NCRISC, CB_RING_BRISC = 0, 1
SEM_READY, SEM_DONE = 0, 1  # the gather's NCRISC -> BRISC handshakes
CB_STAGE, CB_SUM_IN, CB_SUM_OUT, CB_FWD, CB_BWD = 0, 1, 16, 2, 3


@dataclass
class _Family:
    slots: Any
    data: tuple
    seq: Any
    slots_addr: int
    data_addr: tuple
    seq_addr: int
    rows_max: int  # rows a slot holds (its pitch); every core gives the slot buffer this address range
    score: tuple = ()  # the score gather's (barrier, data) GlobalSemaphores on the hub
    score_addr: tuple = ()
    used: bool = False


_STATE: dict[int, _Family] = {}
_PACKED: dict[int, Any] = {}
_RESERVED_ROWS = 1


def reserve_rows(rows: int) -> None:
    """The slots' least row capacity for this process (the MTP verify's rows), set before any mesh state exists so the
    slot buffers are created once at their final size."""

    global _RESERVED_ROWS
    if not 1 <= rows <= ROWS_MAX:
        raise ValueError(f"row_ccl slots hold 1..{ROWS_MAX} rows, got {rows}")
    _RESERVED_ROWS = rows


def packed_input() -> bool:
    """The MoE half's split program also writes its partial as the reduce-scatter's packed rows, so the reduce-scatter
    reads one run per slice (``QWEN38_ROW_RS_PACKED=0``: the reduce-scatter packs the partial's tile rows itself)."""
    return os.environ.get("QWEN38_ROW_RS_PACKED", "1") != "0"


def packed_partial(mesh):
    """The mesh's persistent packed partial: DRAM, one page per slice sized for ROWS_MAX rows (row_ccl.h's packed
    row; a call of fewer rows uses the start of each page)."""
    key = id(mesh)
    if key not in _PACKED:
        raise RuntimeError("row_ccl.prepare(mesh) must run before the packed partial is used (before trace capture)")
    return _PACKED[key]


def _hub_set() -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(HUB, HUB)])


def _new_family(mesh, rows_max: int, transient=None, cores=None) -> _Family:
    """The slots and counters of one user of the line; with ``transient`` (``transient_l1.TransientL1``) the slots are that
    group's: set while it is allocated. ``cores``: the slots' tensor has a shard on each of these (the hub among them): the L1
    under the slots of the others, which the allocator cannot give to anything else, is the caller's."""

    words = (2 * TP_SIZE * slot_stride(rows_max) + SLOT_ALIGN) // 4
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(cores or _hub_set(), [1, words], ttnn.ShardOrientation.ROW_MAJOR),
    )
    shape = (1, 1, 1 if cores is None else cores.num_cores(), words)
    make = lambda: fp.allocate(shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)  # noqa: E731
    slots = make() if transient is None else None
    data = tuple(ttnn.create_global_semaphore(mesh, _hub_set(), 0) for _ in range(2))
    seq = ttnn.create_global_semaphore(mesh, _hub_set(), 0)
    score = tuple(ttnn.create_global_semaphore(mesh, _hub_set(), 0) for _ in range(2))
    aligned = lambda tensor: -(-tensor.buffer_address() // SLOT_ALIGN) * SLOT_ALIGN  # noqa: E731
    family = _Family(
        slots,
        data,
        seq,
        0 if slots is None else aligned(slots),
        tuple(int(ttnn.get_global_semaphore_address(s)) for s in data),
        int(ttnn.get_global_semaphore_address(seq)),
        rows_max,
        score,
        tuple(int(ttnn.get_global_semaphore_address(s)) for s in score),
    )
    if transient is not None:

        def land(tensor):
            family.slots, family.slots_addr = tensor, 0 if tensor is None else aligned(tensor)

        transient.add(make, land)
    return family


def prepare(mesh, rows: int = ROWS_MAX) -> None:
    """Check the mesh's line geometry and create its slot buffers and counters for calls of up to ``rows`` rows (once
    per row capacity; before any trace capture and any call: a larger ``rows`` replaces the slot buffers)."""

    if not 1 <= rows <= ROWS_MAX:
        raise ValueError(f"row_ccl slots hold 1..{ROWS_MAX} rows, got {rows}")
    rows = max(rows, _RESERVED_ROWS)
    gr_fold.line(mesh)
    current = _STATE.get(id(mesh))
    if current is None or current.rows_max < rows:
        if current is not None:
            if current.used:
                raise RuntimeError(f"row_ccl slots grow to {rows} rows after their first call")
            ttnn.deallocate(current.slots)
        _STATE[id(mesh)] = _new_family(mesh, rows)
    if id(mesh) not in _PACKED:
        _PACKED[id(mesh)] = fp.allocate(
            (1, 1, TP_SIZE, slot_bytes(ROWS_MAX) // 2), BF16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )


def line_program(mesh, line, kernels, cbs, semaphores, core, links=(LINK,)):
    """The mesh program of a fused program whose hub ``core`` drives the device line itself: ``kernels(rank, backward,
    forward)`` builds a rank's kernels from the fabric connection arguments of its two directions (of each of ``links`` in turn).
    """

    program = ttnn.MeshProgramDescriptor()
    for rank, (coordinate, node) in enumerate(line.ranks()):
        seed = fp.program_descriptor(kernels(rank, [], []), cbs=cbs, semaphores=semaphores)
        connect = lambda peer: [  # noqa: E731
            arg
            for link in links
            for arg in ttnn.setup_fabric_connection(mesh, node, line.nodes[peer], link, seed, core)
        ]
        backward = connect(rank - 1) if rank > 0 else []
        forward = connect(rank + 1) if rank + 1 < TP_SIZE else []
        program[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(
            kernels=kernels(rank, backward, forward), semaphores=list(seed.semaphores), cbs=list(cbs)
        )
    return program


def _family(mesh, family: str, rows: int) -> _Family:
    if id(mesh) not in _STATE:
        raise RuntimeError(f"row_ccl.prepare(mesh) must run before the first {family} (before trace capture)")
    state = _STATE[id(mesh)]
    if rows > state.rows_max:
        raise RuntimeError(f"row_ccl {family} of {rows} rows: its slots hold {state.rows_max} (prepare(mesh, rows))")
    state.used = True
    return state


def resolve(name: str, mesh, rows: int = 1):
    """The fused collective ``name`` for decode calls of up to ``rows`` rows on ``mesh`` when it is switched on and
    ``mesh`` is a (1, 4) device mesh (state prepared here, at construction), else None: the caller keeps its other
    collective. ``row_gather`` shares its switch with the ``row_gather`` package, which registers the name."""

    from ..registry import enabled

    if TP_SIZE != 4 or not enabled(name) or not isinstance(mesh, ttnn.MeshDevice):
        return None
    if tuple(int(v) for v in mesh.shape) != (1, TP_SIZE):
        return None
    prepare(mesh, rows)
    return {"row_gather": row_gather, "row_reduce_scatter": row_reduce_scatter}[name]


def _row_bf16(tensor, width: int, rows: int | None = None) -> bool:
    """A [1, 1, 1..ROWS_MAX, width] bf16 tile, or with ``rows`` a one-tile [1, 1, 32, width] whose first ``rows`` rows
    are the valid ones."""
    shape = tuple(tensor.shape)
    valid = 1 <= shape[2] <= ROWS_MAX if rows is None else shape[2] == fp.TILE and 1 <= rows <= ROWS_MAX
    return (
        len(shape) == 4
        and shape[:2] == (1, 1)
        and valid
        and shape[3] == width
        and tensor.dtype == BF16
        and tensor.layout == ttnn.TILE_LAYOUT
    )


def admits_gather(local, memory_config=None, *, rows: int | None = None) -> bool:
    mesh = local.device()
    return (
        mesh is not None
        and tuple(int(v) for v in mesh.shape) == (1, TP_SIZE)
        and _row_bf16(local, SLICE_TILES * fp.TILE, rows)
    )


def admits_reduce_scatter(partial, *, topology=None, rows: int | None = None) -> bool:
    mesh = partial.device()
    return (
        mesh is not None
        and tuple(int(v) for v in mesh.shape) == (1, TP_SIZE)
        and _row_bf16(partial, TP_SIZE * SLICE_TILES * fp.TILE, rows)
    )


def _mesh_program(mesh, kernels, *, cbs, semaphores) -> "ttnn.MeshProgramDescriptor":
    """``kernels(rank, ncrisc_connection, brisc_connection)`` per mesh coordinate, with the hub's link-0 connection
    backward (NCRISC) and forward (BRISC) appended to the runtime args (empty at the line's ends)."""

    geometry = gr_fold.line(mesh)
    mesh_program = ttnn.MeshProgramDescriptor()
    for rank, (coordinate, node) in enumerate(geometry.ranks()):
        seed = fp.program_descriptor(kernels(rank, [], []), cbs=cbs, semaphores=semaphores)
        backward = (
            ttnn.setup_fabric_connection(mesh, node, geometry.nodes[rank - 1], LINK, seed, HUB) if rank > 0 else []
        )
        forward = (
            ttnn.setup_fabric_connection(mesh, node, geometry.nodes[rank + 1], LINK, seed, HUB)
            if rank + 1 < TP_SIZE
            else []
        )
        mesh_program[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(
            kernels=kernels(rank, list(backward), list(forward)),
            semaphores=list(seed.semaphores),
            cbs=list(cbs),
        )
    return mesh_program


def _fixed_args(rank: int, src, dst, state: _Family) -> list[int]:
    return [
        rank,
        src.buffer_address(),
        dst.buffer_address(),
        state.slots_addr,
        *state.data_addr,
        state.seq_addr,
    ]


def row_gather(local, memory_config, *, rows: int | None = None):
    """``ttnn.all_gather(local, dim=3, cluster_axis=1, memory_config=memory_config)`` for the valid rows of a
    ``[1, 1, rows, 640]`` bf16 tile (rows <= ROWS_MAX): those rows of the ``[1, 1, rows, 2560]`` result are bitwise the
    all-gather's. With ``rows``, ``local`` is a ``[1, 1, 32, 640]`` tile whose first ``rows`` rows are gathered."""

    if not admits_gather(local, rows=rows):
        raise ValueError(
            f"row_gather takes a [1, 1, 1..{ROWS_MAX}, {SLICE_TILES * fp.TILE}] bf16 tile on the (1, 4) mesh, or a "
            f"32-row tile with rows 1..{ROWS_MAX}"
        )
    mesh = local.device()
    rows = int(local.shape[2]) if rows is None else rows
    state = _family(mesh, "gather", rows)
    out = fp.allocate((1, 1, rows, TP_SIZE * SLICE_TILES * fp.TILE), BF16, ttnn.TILE_LAYOUT, mesh, memory_config)
    hub = _hub_set()
    compile_args = [TP_SIZE, SLICE_TILES, FACE1_OFFSET, SEM_READY, SEM_DONE, rows, state.rows_max]
    compile_args += fp.accessor_args(local) + fp.accessor_args(out)

    def kernels(rank, ncrisc_connection, brisc_connection):
        args = _fixed_args(rank, local, out, state)
        return [
            fp.reader_kernel(GATHER_KERNEL, hub, compile_args, [(HUB, args + ncrisc_connection)]),
            fp.writer_kernel(GATHER_KERNEL, hub, compile_args, [(HUB, args + brisc_connection)]),
        ]

    semaphores = [fp.semaphore_descriptor(SEM_READY, hub), fp.semaphore_descriptor(SEM_DONE, hub)]
    meta = fp.program_meta("row_gather", "row", outputs=((out, None),))
    fp.run_program([local, out], _mesh_program(mesh, kernels, cbs=[], semaphores=semaphores), meta=meta)
    return out


def admits_score_gather(local, bound, *, rows: int, pages: int) -> bool:
    """A DRAM-interleaved bf16 ROW_MAJOR ``[1, 1, >= rows, >= pages * 1024]`` score tile on the (1, 4) mesh and a uint32
    ``[1, 1, 1, 1]`` DRAM bound, on a mesh :func:`prepare` has set up."""

    mesh = local.device()
    shape = tuple(local.shape)
    return (
        mesh is not None
        and id(mesh) in _STATE
        and tuple(int(v) for v in mesh.shape) == (1, TP_SIZE)
        and 1 <= rows <= ROWS_MAX
        and pages >= 1
        and len(shape) == 4
        and shape[:2] == (1, 1)
        and shape[2] >= rows
        and shape[3] >= pages * SCORE_CHUNK
        and local.dtype == BF16
        and local.layout == ttnn.ROW_MAJOR_LAYOUT
        and _dram_interleaved(local)
        and tuple(bound.shape) == (1, 1, 1, 1)
        and bound.dtype == ttnn.uint32
        and bound.layout == ttnn.ROW_MAJOR_LAYOUT
        and _dram_interleaved(bound)
    )


def _dram_interleaved(tensor) -> bool:
    config = tensor.memory_config()
    return config.buffer_type == ttnn.BufferType.DRAM and config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def score_gather(local, bound, *, rows: int, pages: int):
    """The verify rows' block scores gathered for ``qsa_block.score_merge``: chunk c < ceil(bound / 1024) of row r of
    device d's ``local`` (``[1, 1, >= rows, >= pages * 1024]`` bf16 ROW_MAJOR, the indexer's output) at page
    ``(d * rows + r) * pages + c`` of the ``[1, 1, 4 * rows * pages, 1024]`` result on every device, bitwise those pages
    of ``ttnn.all_gather`` of the rows' ``pages`` chunks; the pages past the bound are not written (the bounded top-k
    never reads their columns). One hub-core program over the line fabric (kernels/score_gather.cpp)."""

    if not admits_score_gather(local, bound, rows=rows, pages=pages):
        raise ValueError(
            f"score_gather takes a DRAM bf16 ROW_MAJOR [1, 1, >= {rows}, >= {pages * SCORE_CHUNK}] score tile and a "
            f"uint32 [1, 1, 1, 1] DRAM bound on the (1, 4) mesh, got {tuple(local.shape)} {local.dtype} {local.layout}"
        )
    mesh = local.device()
    state = _family(mesh, "score gather", 1)
    out = fp.allocate((1, 1, TP_SIZE * rows * pages, SCORE_CHUNK), BF16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    hub = _hub_set()
    chunk_bytes = SCORE_CHUNK * fp.ELEMENT_BYTES[BF16]
    cbs = [
        fp.cb_descriptor(CB_RING_NCRISC, BF16, chunk_bytes, SCORE_RING_SLOTS, hub),
        fp.cb_descriptor(CB_RING_BRISC, BF16, chunk_bytes, SCORE_RING_SLOTS, hub),
    ]
    paired = int(os.environ.get(SCORE_GATHER_PAIRED_ENV, "1") != "0")
    compile_args = [TP_SIZE, rows, pages, SEM_READY, CB_RING_NCRISC, CB_RING_BRISC, SCORE_RING_SLOTS, paired]
    compile_args += fp.accessor_args(local) + fp.accessor_args(out) + fp.accessor_args(bound)

    def kernels(rank, ncrisc_connection, brisc_connection):
        args = [rank, local.buffer_address(), out.buffer_address(), bound.buffer_address(), *state.score_addr]
        return [
            fp.reader_kernel(SCORE_GATHER_KERNEL, hub, compile_args, [(HUB, args + ncrisc_connection)]),
            fp.writer_kernel(SCORE_GATHER_KERNEL, hub, compile_args, [(HUB, args + brisc_connection)]),
        ]

    semaphores = [fp.semaphore_descriptor(SEM_READY, hub)]
    meta = fp.program_meta("score_gather", "row", outputs=((out, None),))
    fp.run_program([local, bound, out], _mesh_program(mesh, kernels, cbs=cbs, semaphores=semaphores), meta=meta)
    return out


def row_reduce_scatter(partial, *, topology=None, packed=None, out_rows=None, rows=None, fp32_sum=False):
    """``ttnn.reduce_scatter(partial, dim=3, cluster_axis=1)`` for the valid rows of a ``[1, 1, rows, 2560]`` bf16
    tile (rows <= ROWS_MAX): ``[1, 1, rows, 640]`` bf16 in DRAM, those rows valid. One row is summed in fp32 in rank
    order and rounded once to bf16; more rows are summed in the line reduce-scatter's order with a bf16 rounding per
    add (kernels/row_line_sum_compute.cpp), bitwise ttnn's.

    ``packed``: :func:`packed_partial`, which the program that wrote ``partial`` filled with its packed rows; the
    slices are read from it as one run each. ``out_rows`` = 32: the result is a ``[1, 1, 32, 640]`` tile
    whose rows past the valid ones are not written. With ``rows``, ``partial`` is a 32-row tile whose first ``rows``
    rows are summed. ``fp32_sum``: more rows are summed as one row is (fp32, rank order, one rounding)."""

    if not admits_reduce_scatter(partial, rows=rows):
        raise ValueError(
            f"row_reduce_scatter takes a [1, 1, 1..{ROWS_MAX}, {TP_SIZE * SLICE_TILES * fp.TILE}] bf16 tile on the "
            "(1, 4) mesh"
        )
    rows = int(partial.shape[2]) if rows is None else rows
    mesh = partial.device()
    state = _family(mesh, "reduce_scatter", rows)
    if out_rows not in (None, rows, fp.TILE):
        raise ValueError(f"the reduce-scatter writes {rows} rows into {rows} or {fp.TILE} rows, got {out_rows}")
    out = fp.allocate((1, 1, out_rows or rows, SLICE_TILES * fp.TILE), BF16, ttnn.TILE_LAYOUT, mesh)
    hub = _hub_set()
    tile = fp.TILE_BYTES[BF16]
    pages_per_slot = -(-slot_bytes(rows) // tile)
    cbs = [
        fp.cb_descriptor(CB_STAGE, BF16, slot_bytes(rows), TP_SIZE, hub),
        fp.cb_descriptor(CB_SUM_IN, BF16, tile, pages_per_slot * TP_SIZE, hub),
        fp.cb_descriptor(CB_SUM_OUT, BF16, tile, pages_per_slot, hub),
    ]
    rank_sum = rows == 1 or fp32_sum
    if not rank_sum:
        cbs += [fp.cb_descriptor(CB_FWD, BF16, tile, 2, hub), fp.cb_descriptor(CB_BWD, BF16, tile, 2, hub)]
    source = partial if packed is None else packed
    compile_args = [TP_SIZE, SLICE_TILES, FACE1_OFFSET, CB_STAGE, CB_SUM_IN, CB_SUM_OUT, int(packed is not None)]
    compile_args += [rows, pages_per_slot, state.rows_max]
    compile_args += fp.accessor_args(source) + fp.accessor_args(out)

    def compute(rank):
        if rank_sum:
            return fp.compute_kernel(SUM_KERNEL, hub, [TP_SIZE, CB_SUM_IN, CB_SUM_OUT, pages_per_slot], fp32_dest=True)
        return fp.compute_kernel(
            LINE_SUM_KERNEL, hub, [TP_SIZE, CB_SUM_IN, CB_SUM_OUT, pages_per_slot, rank, CB_FWD, CB_BWD]
        )

    def kernels(rank, ncrisc_connection, brisc_connection):
        args = _fixed_args(rank, source, out, state)
        return [
            fp.reader_kernel(REDUCE_SCATTER_KERNEL, hub, compile_args, [(HUB, args + ncrisc_connection)]),
            fp.writer_kernel(REDUCE_SCATTER_KERNEL, hub, compile_args, [(HUB, args + brisc_connection)]),
            compute(rank),
        ]

    meta = fp.program_meta("row_reduce_scatter", "row", outputs=((out, 3),))
    io = [partial, out] if packed is None else [partial, packed, out]
    fp.run_program(io, _mesh_program(mesh, kernels, cbs=cbs, semaphores=[]), meta=meta)
    return out


def row_reduce_scatter_composed(partial, *, topology=None):
    return ttnn.reduce_scatter(
        partial,
        dim=3,
        cluster_axis=TP_AXIS,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        topology=topology or ttnn.Topology.Linear,
    )


register(
    FusedKernel(
        name="row_reduce_scatter",
        replaces="the MoE half's decode output reduce_scatter 2560 -> 640 (bf16)",
        tolerance=COMPONENT,
        fused=row_reduce_scatter,
        composed=row_reduce_scatter_composed,
        component_proof="fp32 rank-order sum, one bf16 rounding; judged end to end",
        admits=admits_reduce_scatter,
    )
)
