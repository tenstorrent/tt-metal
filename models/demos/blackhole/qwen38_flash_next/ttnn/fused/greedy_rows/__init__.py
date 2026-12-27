# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``greedy_rows``: from the MTP rows' local logits to what the next step reads, as ONE program: the greedy id of every
row and, on request, the acceptance of the drafts and the ids' embedding rows.

1. the scan cores (every core beside the hub's column) read rows 0 .. rows - 1 of their run of logits tiles, one DRAM
   request a tile, and post each row's maximum and its lowest id to the hub (row_ccl's core);
2. the hub reduces them, exchanges one packet over the device line in row_ccl's slots, and takes the first maximum of
   ``value - owner x GREEDY_TIE_BREAK_EPS`` in owner order, the op chain's rule in the same float32 arithmetic;
3. it writes the ids (fp32 lanes past the rows hold the zero-embedding sentinel), counts the accepted drafts, and reads
   the ids' rows of the column-sharded embedding table into a tile row.

Replaces the scan, merge, gather and resolve programs, the lane relayouts, the eight programs of ``accept_rows`` and the
token embedding's four to six."""

from __future__ import annotations

import struct
from typing import Any, NamedTuple

import ttnn

from ...contracts import TP_SIZE
from .. import gr_fold, halfprog, row_ccl
from .. import program as fp
from ..registry import BITWISE, FusedKernel, enabled, register

NAME = "greedy_rows"
ROWS_MAX = 8
LOCAL_VOCAB, LOCAL_HIDDEN = 62080, 640
PACKED_BYTES = 64
TIE_BREAK = 2.0**-16  # embedding.GREEDY_TIE_BREAK_EPS
SENTINEL = -1.0  # embedding.ZERO_EMBEDDING_TOKEN
SCAN_COLUMNS = ((0, 5), (7, 11))
CB = 0
HUB_BYTES = 4096 + 512 + ROWS_MAX * 1280
FP32, U32, BF16 = ttnn.float32, ttnn.uint32, ttnn.bfloat16
KERNELS = {name: fp.kernel_source(NAME, f"{name}.cpp") for name in ("scan", "hub", "pick_row")}


class Accept(NamedTuple):
    """The accepted drafts ``a`` as an fp32 tile, an fp32 lane and a uint32 lane, and the id of row ``a`` (fp32 lane)."""

    tile: Any
    lane: Any
    index: Any
    next_token: Any


class Result(NamedTuple):
    lanes: Any
    accept: Accept | None
    embedding: Any


class Resources:
    """The scan cores' split of the logits (made before any trace capture)."""

    def __init__(self, mesh) -> None:
        self.mesh, self.line = mesh, gr_fold.line(mesh)
        self.hub = (int(row_ccl.HUB.x), int(row_ccl.HUB.y))
        grid = mesh.compute_with_storage_grid_size()
        ranges = [(x0, min(x1, int(grid.x) - 1)) for x0, x1 in SCAN_COLUMNS]
        if any(x0 <= self.hub[0] <= x1 for x0, x1 in ranges):
            raise ValueError(f"{NAME}'s hub {self.hub} lies in a scan column")
        cores = [(x, y) for x0, x1 in ranges for x in range(x0, x1 + 1) for y in range(int(grid.y))]
        self.ranges = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(x0, 0), ttnn.CoreCoord(x1, int(grid.y) - 1)) for x0, x1 in ranges]
        )
        tiles = LOCAL_VOCAB // fp.TILE
        base, extra = divmod(tiles, len(cores))
        self.runs, first = [], 0
        for i, core in enumerate(cores):
            count = base + (i < extra)
            self.runs.append((ttnn.CoreCoord(*core), [first, count, i]))
            first += count
        self.most = base + bool(extra)


_RESOURCES: dict[int, Resources] = {}


def resources(mesh) -> Resources:
    if id(mesh) not in _RESOURCES:
        _RESOURCES[id(mesh)] = Resources(mesh)
    return _RESOURCES[id(mesh)]


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def greedy_rows(
    res: Resources, logits, *, rows: int, drafts=None, pick=None, table=None, embedding=None, maxima=None
) -> Result:
    """``logits``: this device's bf16 tile row ``[1, 1, rows, 62080]``, or None with ``maxima``, every row's largest logit on
    this device as ``lanes_head.consumer`` leaves it (uint32 pages ``[1, 1, rows, 16]``; then no core scans). ``drafts`` (fp32 lanes ``[d_1 .. d_k,
    sentinel ..]``): also the :class:`Accept` of rows 0 .. k. ``pick`` (a uint32 lane): only the id of that row.
    ``table`` (this device's 640 columns of the embedding, ROW_MAJOR): also the ids' embedding, ``[1, 1, 32, 640]`` with
    ``rows`` valid rows, or ``[1, 1, 1, 640]`` for one id (``embedding``: the tensor that takes it). ``lanes`` is ``[1, 1, 1, 32]``, for one id ``[1, 1, 1, 1]``.
    """

    mesh = res.mesh
    if maxima is not None and (tuple(int(v) for v in maxima.shape)[:3] != (1, 1, rows) or maxima.dtype != U32):
        raise ValueError(f"{NAME} takes uint32 maxima of {rows} rows, got {maxima.dtype} {maxima.shape}")
    if maxima is None and (tuple(int(v) for v in logits.shape) != (1, 1, rows, LOCAL_VOCAB) or logits.dtype != BF16):
        raise ValueError(f"{NAME} takes bf16 logits [1, 1, {rows}, {LOCAL_VOCAB}], got {logits.dtype} {logits.shape}")
    if not 1 <= rows <= ROWS_MAX:
        raise ValueError(f"{NAME} takes 1..{ROWS_MAX} rows, got {rows}")
    one = rows == 1 or pick is not None
    if one and drafts is not None:
        raise ValueError(f"{NAME} accepts drafts against every row's id")
    rm, tile = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
    scalar = lambda dtype, layout=rm: fp.allocate((1, 1, 1, 1), dtype, layout, mesh)
    lanes = scalar(FP32) if one else fp.allocate((1, 1, 1, fp.TILE), FP32, rm, mesh)
    accept = None if drafts is None else Accept(scalar(FP32, tile), scalar(FP32), scalar(U32), scalar(FP32))
    if (embedding is not None) > (table is not None):
        raise ValueError(f"{NAME} fills an embedding from its table")
    if table is not None and embedding is None:
        embedding = fp.allocate((1, 1, 1 if one else fp.TILE, LOCAL_HIDDEN), BF16, tile, mesh)

    state = row_ccl._family(mesh, NAME, 1)
    stride = row_ccl.slot_stride(state.rows_max)
    hub_noc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*res.hub))
    hub_core, hub = ttnn.CoreCoord(*res.hub), halfprog.core_set([res.hub])
    everyone = hub if logits is None else ttnn.CoreRangeSet(list(res.ranges.ranges()) + list(hub.ranges()))
    run_bytes = (512 + rows * 32 + 63) // 64 * 64
    # one circular buffer on every core, so at one address: the posts land in the hub's, behind its staging
    cb_bytes = HUB_BYTES + max(len(res.runs), rows) * PACKED_BYTES
    if logits is not None:
        cb_bytes = max(cb_bytes, PACKED_BYTES + res.most * run_bytes)
    cbs = [fp.cb_descriptor(CB, BF16, cb_bytes, 1, everyone)]
    semaphores = [fp.semaphore_descriptor(i, everyone) for i in range(3)]
    scans = []
    if logits is not None:
        scans = [fp.reader_kernel(KERNELS["scan"], res.ranges, [CB, rows] + fp.accessor_args(logits), res.runs)]
        scans[0].common_runtime_args = [logits.buffer_address(), HUB_BYTES, hub_noc.x, hub_noc.y]

    tensors = [lanes, drafts, *(accept or (None,) * 4), pick, table, embedding, maxima]
    bound = [lanes if t is None else t for t in tensors]
    hub_ct = [rows, int(one), int(drafts is not None), int(pick is not None), int(table is not None)]
    hub_ct += [CB, LOCAL_VOCAB, _bits(TIE_BREAK), _bits(SENTINEL)] + [a for t in bound for a in fp.accessor_args(t)]
    defines = [] if maxima is None else [("GREEDY_MAXIMA", "1")]

    def kernels(rank, backward, forward):
        args = [rank, state.slots_addr, stride, *state.data_addr, state.seq_addr, HUB_BYTES, len(res.runs)]
        args += [t.buffer_address() for t in bound]
        return [
            *scans,
            fp.reader_kernel(KERNELS["hub"], hub, hub_ct, [(hub_core, args + backward)], defines=defines),
            fp.writer_kernel(KERNELS["hub"], hub, hub_ct, [(hub_core, args + forward)], defines=defines),
        ]

    written = [t for t in (lanes, *(accept or ()), embedding) if t is not None]
    read = [t for t in (logits, maxima, drafts, pick, table) if t is not None]
    fp.run_program(read + written, row_ccl.line_program(mesh, res.line, kernels, cbs, semaphores, hub_core))
    reference = table if logits is None else logits  # its topology is the model's (1, 4) mesh
    for t in written:
        fp.stamp_topology(t, reference, 3 if t is embedding else None)
    return Result(lanes, accept, embedding)


def pick_row(source, index, out) -> None:
    """``out [1, B, 1, W]`` <- row ``index`` (a uint32 lane) of the bf16 tiles ``source [1, B, 32, W]``, on one core per
    branch."""

    mesh = source.device()
    branches, tiles = int(source.shape[1]), int(source.shape[3]) // fp.TILE
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, branches - 1))])
    tensors = [source, index, out]
    kernel = fp.reader_kernel(
        KERNELS["pick_row"],
        cores,
        [CB] + [a for t in tensors for a in fp.accessor_args(t)],
        [(ttnn.CoreCoord(0, b), [t.buffer_address() for t in tensors] + [b * tiles, tiles]) for b in range(branches)],
    )
    cb = fp.cb_descriptor(CB, BF16, 64 + tiles * 128, 1, cores)
    fp.run_program(tensors, fp.program_descriptor([kernel], cbs=[cb]))


def serves(mesh, rows: int) -> bool:
    """Whether the MTP bodies end in this program: switched on, on the TP=4 line."""

    return (
        1 <= rows <= ROWS_MAX
        and TP_SIZE == 4
        and enabled(NAME)
        and isinstance(mesh, ttnn.MeshDevice)
        and tuple(int(v) for v in mesh.shape) == (1, TP_SIZE)
    )


def composed(logits, **_):
    raise RuntimeError(f"{NAME}'s chain is mtp_v2's _resolve_rows, accept_rows and the embedding of the token row")


register(
    FusedKernel(
        name=NAME,
        replaces="the MTP rows' greedy candidates, gather and resolve, the draft acceptance and the ids' embedding",
        tolerance=BITWISE,
        fused=greedy_rows,
        composed=composed,
    )
)
