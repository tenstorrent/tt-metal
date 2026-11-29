# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One decode block boundary (Task 113): the TP reduction of the block output, the hyper-connection write and the next
hyper-connection's read (its stream norms, low-rank gate and stream sum) behind one call.

  partial (per chip) --TP reduce / gather--> y;  h' = h + y * 2 g_s;  (x, g') = read(h')

Decode on the (8, 4) Galaxy, one user per chip: a mesh row's residual h is [1, 1, users, 4 * 2560] bf16 (one tile row,
replicated over the row's 4 chips). The block before the boundary ends in a partial per chip: GDN and MoE a TP partial
sum ([1, 1, users, H], fp32 for GDN, bf16 for MoE), the attention its own user's full output ([1, 1, 1, H], gathered
over the row: "gather"). tests/boundary_reference.py is the math at the device's rounding points.

Modes (DecodeBoundary.mode, the active-configuration line's fused_boundary):
- "staged": the existing programs in sequence: ttnn.all_reduce / all_gather, the fused hyper-connection write
  (tt/fused/hc_write.py) and read (hc_read.py). Bitwise the unfused layer: the reference the fused stages are tested
  against.
- "fused_write" (stage 1, the default with the switch on): the TP reduce as before (ttnn.all_reduce / all_gather, or
  Task 112's persistent-buffer reducer), then the read's program A with the write in front (hc_read.hc_read_a(
  write=WriteStage)): h' is made, written and normalized in one program, then hc_read_b. The GDN's fp32 y is rounded
  to bf16 inside that program (by ttnn.typecast's conversion, before the multiply, where the staged mode's typecast
  rounds it). The residual update h + 2 g y is the staged mode's addcmul rounded once from the fp32 dest
  (kernels/hc_read/write_addcmul.h); on the Galaxy ~1% of its elements land 1 bf16 ulp from the staged mode's, nothing
  further (tests/test_galaxy_boundary.py ONE_ULP_MODES; through the whole model: test_galaxy_boundary_model.py). Per
  boundary: the write program, the residual's DRAM round trip and, for GDN, the typecast program and its bf16 copy of y
  fewer. Shapes the fused programs do not take (prefill) run the staged path. Where the read hyper-connection runs
  the merged read (HyperConnection.read_v2, QWEN38_HC_READ_V2, Task 137) and it takes the operands, programs A and B
  are one program with the write in front (hc_read.hc_read_v2(write=WriteStage)), bitwise the two.
- later (plan() below is its layout): the TP reduction inside the boundary, the row's partials received into
  persistent L1 slots inside the program, with Task 112's buffer / semaphore convention, and summed in slot order (fp32,
  MoE partials then not bitwise the chain's bf16 reduce-scatter). Until then the decoder layer passes y reduced by the
  block (the TP reduce's CCL launches are unchanged by this module); that stage is a follow-up of its own.

Switch: QWEN38_FUSED_BOUNDARY (tt/run_config.py), off by default until the fused mode is Galaxy-validated.
"""

from dataclasses import dataclass

import ttnn
from models.demos.qwen38_flash_next.tt.fused import hc_read
from models.demos.qwen38_flash_next.tt.fused import program as fp

REDUCE, GATHER = "reduce", "gather"
KINDS = (REDUCE, GATHER)
STAGED = "staged"
FUSED_WRITE = "fused_write"
MODES = (STAGED, FUSED_WRITE)

FACE = (
    16  # a 32x32 tile is 4 row-major 16x16 faces: (rows 0-15, cols 0-15), (0-15, 16-31), (16-31, 0-15), (16-31, 16-31)
)
# Blackhole NoC (tt_metal/hw/inc/internal/tt-1xx/blackhole/noc/noc_parameters.h): DRAM reads 64 B aligned, L1 16 B.
DRAM_READ_ALIGNMENT_BYTES = 64
L1_ALIGNMENT_BYTES = 16
ELEMENT_BYTES = {ttnn.bfloat16: 2, ttnn.float32: 4}
WORKER_L1_BYTES = (
    1_572_864  # Blackhole Tensix L1 (research/HW.md: worker_l1_size); kernels and firmware take part of it
)


def compact_rows(rows, dtype):
    """The partial rows the fused boundary sends: rows rounded up so a face's run of rows is a whole number of DRAM read
    alignments (bf16 rows are 32 B, so an even count; fp32 rows 64 B, any count), at most a tile."""
    if not 1 <= rows <= fp.TILE:
        raise ValueError(f"{rows} rows: the boundary takes one tile row (1..{fp.TILE})")
    row_bytes = FACE * ELEMENT_BYTES[dtype]
    step = max(1, DRAM_READ_ALIGNMENT_BYTES // row_bytes)
    return min(fp.TILE, -(-rows // step) * step)


def row_segments(rows, dtype):
    """(byte offset in the tile, bytes) of the first `rows` rows of a TILE page, face by face: the runs a sender reads
    out of a partial tile, back to back in its compact form, and a receiver writes back."""
    row_bytes = FACE * ELEMENT_BYTES[dtype]
    face_bytes = FACE * row_bytes
    top, bottom = min(rows, FACE), max(rows - FACE, 0)
    segments = [(0, top * row_bytes), (face_bytes, top * row_bytes)]
    if bottom:
        segments += [(2 * face_bytes, bottom * row_bytes), (3 * face_bytes, bottom * row_bytes)]
    return tuple(segments)


@dataclass(frozen=True)
class BoundaryPlan:
    """The fused boundary's layout on one chip (the same on every chip). Workers are hc_read_a's: worker k owns residual
    tiles [k * tpc, (k + 1) * tpc), all of stream k // cps, i.e. hidden tiles (k % cps) * tpc ... of that stream. Column
    group j (j < cps) is the tpc hidden tiles every stream's worker j, j + cps, ... needs from y; its receiver is
    worker j (stream 0), which owns the group's receive slots: tp slots of `slot_bytes`, slot r written by the chip of
    ring index r (its own by a NoC copy, the others by one fabric packet each)."""

    streams: int
    hidden_tiles: int
    rows: int
    tp: int
    partial_dtype: object
    tpc: int
    cps: int
    workers: tuple
    receivers: tuple
    compact_rows: int
    segments: tuple
    slot_bytes: int  # one chip's tpc partial tiles, compact
    packets_per_chip: int  # fabric packets a chip sends (each multicast along the row ring, both directions)
    worker_cb_bytes: int  # L1 of a worker's circular buffers: hc_read_a's plus the boundary's

    @property
    def payload_bytes(self):
        """Bytes a chip publishes per boundary (its whole compact partial)."""
        return self.slot_bytes * self.cps


def _cb_bytes(table, pages):
    return sum(fp.TILE_BYTES[dtype] * (pages.get(p, p) if isinstance(p, str) else p) for _, dtype, p in table.values())


def plan(streams, hidden_tiles, rows, tp, partial_dtype, ndi, grid, max_payload_bytes):
    """The fused boundary's layout (BoundaryPlan) for a residual of streams x hidden_tiles tiles, `rows` rows of users,
    tp chips per row, the partial in partial_dtype, the next read's ndi W_di tiles on a compute grid (CoreCoord).
    Raises ValueError where the layout does not fit (grid, packet size, L1)."""
    if partial_dtype not in ELEMENT_BYTES:
        raise ValueError(f"partial dtype {partial_dtype}: bf16 or fp32")
    workers, reducers, cps = hc_read.layout(streams, hidden_tiles, ndi, grid)
    tpc = hc_read.TILES_PER_WORKER
    kept = compact_rows(rows, partial_dtype)
    segments = row_segments(kept, partial_dtype)
    assert all(off % L1_ALIGNMENT_BYTES == 0 and n % DRAM_READ_ALIGNMENT_BYTES == 0 for off, n in segments), segments
    slot_bytes = tpc * sum(n for _, n in segments)
    if slot_bytes > max_payload_bytes:
        raise ValueError(f"a column group's {slot_bytes} B do not fit one fabric packet ({max_payload_bytes} B)")

    # hc_read_a's worker and shared CBs, sized as hc_read_a sizes them for this layout.
    bounds = hc_read._group_bounds(len(workers), len(reducers))
    pages = {"cps": cps, "ndi": ndi, "wdi": tpc * ndi, "group": max(b - a for a, b in zip(bounds, bounds[1:]))}
    read_a = _cb_bytes(hc_read.WORKER_CBS, pages) + _cb_bytes(hc_read.SHARED_CBS, pages)
    # The boundary's own: the tp received tiles of the worker's columns (expanded from the slots, partial dtype), the
    # residual and gain tiles, y (bf16) and h' (bf16, written out and kept as the norm's input).
    partial_tile = fp.TILE_BYTES[partial_dtype]
    bf16_tile = fp.TILE_BYTES[ttnn.bfloat16]
    own = tp * tpc * partial_tile + tpc * bf16_tile + bf16_tile + tpc * bf16_tile + tpc * bf16_tile
    worker_cb_bytes = read_a + own + (tp * slot_bytes)  # the receivers' slots, counted on every worker (upper bound)
    if worker_cb_bytes > WORKER_L1_BYTES // 2:
        raise ValueError(f"{worker_cb_bytes} B of worker CBs leave too little of the {WORKER_L1_BYTES} B L1")
    return BoundaryPlan(
        streams=streams,
        hidden_tiles=hidden_tiles,
        rows=rows,
        tp=tp,
        partial_dtype=partial_dtype,
        tpc=tpc,
        cps=cps,
        workers=tuple(workers),
        receivers=tuple(workers[:cps]),
        compact_rows=kept,
        segments=segments,
        slot_bytes=slot_bytes,
        packets_per_chip=cps,
        worker_cb_bytes=worker_cb_bytes,
    )


def fused_supports(h, gains, write_hc, read_hc):
    """Whether the fused mode takes these operands: the decode form both fused hyper-connection programs take (one tile
    row of interleaved bf16 TILE, tt/fused/hc_write.py and hc_read.py) and both hyper-connections fused. Otherwise it
    runs the staged path (prefill). The staged mode takes any operands its hyper-connections take."""
    if not (write_hc.fused and read_hc.fused and write_hc.combine):
        return False
    if not (fp.is_row_tile(h) and fp.is_row_tile(gains)):
        return False
    return hc_read.supports(h, read_hc.norm_scale_all, read_hc.w_di, read_hc.w_up, read_hc.hc_count, read_hc.combine)


def _read_with_write(h, read_hc, write):
    """read_hc's fused read of h with the write stage in front -> (h', x, g'): the merged read (hc_read.hc_read_v2)
    where read_hc runs it (HyperConnection.runs_read_v2), else program A then program B."""
    if read_hc.runs_read_v2(h):
        return hc_read.hc_read_v2(
            h,
            read_hc.norm_scale_all,
            read_hc.w_di,
            read_hc.w_up,
            read_hc.hc_count,
            read_hc.eps,
            read_hc.combine,
            write=write,
        )
    h_new, xn, act, next_gains = hc_read.hc_read_a(
        h,
        read_hc.norm_scale_all,
        read_hc.w_di,
        read_hc.hc_count,
        read_hc.eps,
        read_hc.combine,
        write=write,
    )
    x = hc_read.hc_read_b(act, xn, read_hc.w_up, read_hc.hc_count)
    ttnn.deallocate(xn)
    ttnn.deallocate(act)
    return h_new, x, next_gains


class DecodeBoundary:
    """A decode block boundary of one kind: REDUCE (the GDN / MoE TP partial sums) or GATHER (each chip's attention
    output for its own user, row c of the row's users)."""

    def __init__(self, mesh, kind, tp_axis=1, mode=FUSED_WRITE, reducer=None):
        """mode: STAGED or FUSED_WRITE (module docstring). reducer: Task 112's persistent-buffer TP reducer
        (tt/tp_async_reduce.py TPAsyncReducer, its reduce(partial, decode=True) and its begin_step / slot alternation),
        used for REDUCE partials; None: ttnn.all_reduce."""
        if kind not in KINDS:
            raise ValueError(f"boundary kind {kind!r}: one of {KINDS}")
        if mode not in MODES:
            raise ValueError(f"boundary mode {mode!r}: one of {MODES}")
        self.mesh = mesh
        self.kind = kind
        self.tp_axis = tp_axis
        self.mode = mode
        self.reducer = reducer

    def block_output(self, partial):
        """The row's block output from this chip's partial ([1, 1, users, H] REDUCE, [1, 1, 1, H] GATHER), DRAM
        interleaved (what the write takes)."""
        if self.kind == REDUCE:
            if self.reducer is not None:
                return self.reducer.reduce(partial, decode=True)
            return ttnn.all_reduce(partial, cluster_axis=self.tp_axis, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.all_gather(partial, dim=2, cluster_axis=self.tp_axis, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _fused_write(self, h, y, gains, read_hc):
        """Stage 1: the write folded into the read's program A, then program B (or both as the merged read where
        read_hc runs it: _read_with_write) -> (h', x, g'), or None where the fused programs do not take the operands. A
        GDN's fp32 y goes in as it is: program A rounds it to bf16 as forward_post's typecast does (hc_read.WriteStage).
        """
        if not hc_read.write_supports(h, y, gains, read_hc.hc_count):
            return None
        return _read_with_write(h, read_hc, hc_read.WriteStage(y, gains))

    def __call__(self, h, gains, write_hc, read_hc, *, y=None, partial=None):
        """h [1, 1, N, S*H] the residual, gains the write's (write_hc.forward_pre's), and the block output as either y
        (already reduced / gathered by the block, [1, 1, N, H]) or this chip's partial -> (h' [1, 1, N, S*H], x the
        next block's input [1, 1, N, H], g' the next write's gains, None when read_hc is the final mixer).
        The caller keeps h, gains, y and partial."""
        if (y is None) == (partial is None):
            raise ValueError("pass the block output as exactly one of y (reduced) or partial (this chip's)")
        owned = y is None
        if owned:
            y = self.block_output(partial)
        try:
            if self.mode == FUSED_WRITE and fused_supports(h, gains, write_hc, read_hc):
                fused = self._fused_write(h, y, gains, read_hc)
                if fused is not None:
                    return fused
            h_new = write_hc.forward_post(h, y, gains)
        finally:
            if owned:
                ttnn.deallocate(y)
        if read_hc.combine:
            x, next_gains = read_hc.forward_pre(h_new)
        else:
            x, next_gains = read_hc.mix(h_new), None
        return h_new, x, next_gains
