# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""PB.7C attempt 3 (OWNER 2026-11-20 19:50, OV-67, PACKED_GLUED_DYNAMIC=on): a glued chunk's per-chunk tables derived
ON THE DEVICE from the chunk header, which arrives in the same upload as the token ids.

The header (tt-d-gen's G1 fields, drafts/tt_d_gen_packed_ask.md): HDR_WORDS uint32 words
``[n, (slot, actual_start, actual_end, global_write_start) x GLUED_SEGS, 0...]``, appended to every SP row's shard of
the engine input (``[SP, 1, W + HDR_WORDS]``: the ids, then the header; tt/packed_device.make_input). Nothing else
about the layout is uploaded: every table below is made by a prepared program (one kernel source, one section a
program, the chip's index baked in at build, the header's byte offset a per-run value) that reads the header and
writes a persistent output (allocated once, pinned). A program's cache key holds shapes and section parameters only
(the indexer's chunk / ratio / capacity, a compressed row count, a segment count): no layout is a key.

    keep    each chip's rows below the used rows: 1.0 / 0.0 ([1, 1, R, 1] bf16 TILE a chip; GluedGeo.keep_rows), and
            the MoE head's actual_end word of the chip's SP row (r W + its real rows; tt/packed.real_prefix)
    region  each row's window index list in the glued region ([1, 1, R, 128] uint32 RM a chip; GluedGeo.region_lists;
            a per-run mask of the segments whose carry is masked: class 0)
    ckeep   the chunk's n compressed rows below the used rows ([1, 1, n, 1] bf16 TILE, every chip; GluedCall._ckeep)
    idx     per pass p < GLUED_SEGS: the top-k valid length of each chip ([1, 1, 1, 1] uint32), and for the candidate
            indexer the pool's valid length and its -inf cap row ([1, 1, 1, ctopk] bf16 TILE); for a plain indexer's block
            pre-selection (PB.BM, INDEXER_BLOCK_SELECT: block A3 > 1) its valid length in blocks; the ChipRows piece
            tables (keeps, candidate keeps; GluedCall._index_dynamic's Call pieces) in one
            [1, 1, 1, N_TABLES x TABLE_WORDS] uint32 page a chip, at fixed table slots (``slot``)
    srv     the server-order index rows of the segments that write ((d + off) mod S: GluedCall._srv), concatenated
            ([1, 1, 1, n W] uint32 a chip, its SP row's; per-run values: which segments)

The host keeps what decides the op sequence (passes, which calls run, which segments write: from the descriptor it
holds), never a table. tests/packed/test_glued_derive_ops.py checks every output against the host functions it
replaces (GluedGeo / GluedCall / Call) on random layouts.

NC.7 (OWNER 2026-11-27, native C++ port series): the programs run as the native C++ op ttnn.chunk_program (kind
derive: the kernel in ttnn/cpp/ttnn/operations/chunk_program/device/kernels/derive.cpp, one accessor config for its
DRAM-interleaved outputs, the section switches as defines). ``Derive.begin`` runs, in ONE program on the chunk's
header, every value-free section (keep, ckeep, idx: no per-call value) that an earlier chunk made, each on its own
cores (the same kernel and bytes); a section first met mid-chunk (warm-up) runs alone and joins the begin program from
the next chunk on; region and srv take per-call values from the host's chunk state (the masked carries of a layer,
which segments write) and run alone at their call. P1.8 (OWNER 2026-12-01): the Python prepared route is gone with
ttnn.bringup.prepare_program / run_prepared. CU.1 (OWNER 2026-12-02) removed the Python kernel string and descriptor
builder (``_KERNEL``, ``Derive._source`` / ``_build``; bringup/REMOVED.md); the native op carries the kernel.
"""

from __future__ import annotations

import torch

import ttnn

from .ccl import pin
from .common import DRAM, SP_AXIS, TP_AXIS
from .packed import GLUED_MAX
from .settings import fabric_mesh

GLUED_SEGS = GLUED_MAX  # PK8.1: PACKED_SEGS_MAX (8; 6 before)
# header words: n + 4 x GLUED_SEGS fields, rounded up to 16 words (64 bytes) and at least 32: 32 (128 bytes) at 6
# segments, 48 (192 bytes) at 8 (PK8.1: the G1 ask's 32 words hold 7 segments at most)
HDR_WORDS = max(32, -(-(1 + 4 * GLUED_SEGS) // 16) * 16)
N_TABLES = 64  # (tt/packed_glued: ChipRows tables a chunk, words a table)
TABLE_WORDS = 32
WINDOW = 128
REGION_CORES = 16  # region rows split over this many cores a chip (data movement only)


def cwrite_fast() -> bool:
    """PB.GAP (PACKED_CWRITE_FAST=on, its only value since CU.1): the batched ckeep kernel (and, in
    tt/compressor.write_lanes, the packed served writes read through update_padded_kv_cache's input row window instead
    of a slice a segment)."""
    return True


def _bsel(params: tuple) -> bool:
    """PB.BM (INDEXER_BLOCK_SELECT): an idx program of a plain indexer with a block (A3 > 1) also writes each pass's
    block counts (the valid length in blocks: lens / A3) at outputs GLUED_SEGS + p."""
    return len(params) >= 6 and not bool(params[5]) and int(params[3]) > 1


def slot(kind: str, p: int, long_: bool = False) -> int:
    """The ChipRows table slot of the idx program's piece tables: 'keep' (pass p's top-k rows -> its segment's rows),
    'cand' (the candidate pool's keep rows of the chips whose pool is long / short). Chip-aligned lanes: no phase
    tables (CU.3 removed them with the back-to-back layout; the slots kept their places)."""
    S = GLUED_SEGS  # (PK8.1: the derive kernel's slots follow its segment count; 6: the slots before)
    if kind == "keep":
        return S + p
    assert kind == "cand", kind
    return 3 * S + 2 * S * int(long_) + p


def header_words(desc) -> list:
    """The chunk header of a glued chunk (tt/packed.GluedChunk) as HDR_WORDS ints (tt-d-gen's G1 fields)."""
    segs = list(desc.segments)
    assert 1 <= len(segs) <= GLUED_SEGS, len(segs)
    w = [len(segs)]
    for s in segs:
        w += [int(s.slot), int(s.start), int(s.end), int(s.gws)]
    return w + [0] * (HDR_WORDS - len(w))


# NC.7: the derive kernel's section codes (chunk_program_program_factory.cpp derive)
_CODE = {"keep": 0, "region": 1, "ckeep": 2, "idx": 3, "srv": 4}
_VALUE_FREE = ("keep", "ckeep", "idx")


def _twin(okey: tuple):
    """NC.7: the other form of a plain indexer's idx section (block 1 <-> the block pre-selection's BSEL_BLOCK), or
    None (another kind, a candidate indexer)."""
    kind, params = okey
    if kind != "idx" or bool(params[5]):
        return None
    from .indexer import BSEL_BLOCK

    return (kind, tuple(params[:3]) + ((BSEL_BLOCK if int(params[3]) == 1 else 1),) + tuple(params[4:]))


class Derive:
    """The per-chunk derive programs of a mesh (persistent outputs; ``begin`` a chunk, then each output on first use)."""

    def __init__(self, mesh, chunk: int, block: int, align: int):
        self.mesh = mesh
        self.align = int(align)  # PB.9G: rows a chip of chip-aligned lanes (CU.3: the only layout)
        self.sp, self.tp = int(mesh.shape[SP_AXIS]), int(mesh.shape[TP_AXIS])
        self.n = self.sp * self.tp
        self.chunk, self.block = int(chunk), int(block)
        self.R = self.chunk // self.n
        self.W = self.chunk // self.sp
        assert self.R % 32 == 0 and self.R >= WINDOW, (self.chunk, self.n)
        assert self.align == self.R, f"glued_derive: chip-aligned lanes only (align {self.align}, {self.R} rows a chip)"
        self._outs: dict = {}
        self.hdr = None  # (tensor, byte offset) of this chunk's header
        self._up = None  # (the fallback upload of this chunk's header)
        self._ran: dict = {}
        self.stats = {"chunks": 0, "header_uploads": 0, "runs": 0, "begin_runs": 0}
        self._nplans: dict = {}  # NC.7: (sections, ...) -> the native plan
        self._fused: list = []  # NC.7: the value-free (kind, params) the begin program makes, in first-use order

    # ------------------------------------------------------------------ the chunk
    def begin(self, desc, inp=None) -> None:
        """A new chunk: its header is in ``inp`` (the engine input [SP, 1, W + HDR_WORDS], tt/packed_device.make_input)
        or, without one (tests driving run_chunk with host ids), uploaded here as the only per-chunk upload."""
        self.end()
        self.stats["chunks"] += 1
        if inp is not None and int(inp.shape[-1]) == self.W + HDR_WORDS:
            self.hdr = (inp, self.W * 4)
        else:
            w = torch.tensor(header_words(desc), dtype=torch.int64).to(torch.int32).view(1, 1, 1, HDR_WORDS)
            self._up = ttnn.from_torch(
                w,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                memory_config=DRAM,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
            self.stats["header_uploads"] += 1
            self.hdr = (self._up, 0)
        if getattr(self, "_fused", None) is None:  # (DS41-353: a held instance from before a reload)
            self._fused, self._nplans = [], {}
            self.stats.setdefault("begin_runs", 0)
        if self._fused:  # NC.7: every value-free section in ONE program
            self._run_native(list(self._fused), [])
            for okey in self._fused:
                self._ran[okey] = ()
            self.stats["begin_runs"] += 1

    def end(self) -> None:
        self._ran = {}
        self.hdr = None
        if self._up is not None:
            if self._up.is_allocated():
                ttnn.deallocate(self._up)
            self._up = None

    # ------------------------------------------------------------------ outputs
    def _alloc(self, shape, dtype, layout, per_chip: bool) -> ttnn.Tensor:
        """A persistent output: ``shape`` a chip ([SP, TP, ...] sharded when per_chip, replicated otherwise)."""
        if per_chip:
            host = torch.zeros(self.sp, self.tp, *shape[2:])
            mapper = ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=(0, 1))
        else:
            host = torch.zeros(*shape)
            mapper = ttnn.ReplicateTensorToMesh(self.mesh)
        if dtype == ttnn.uint32:
            host = host.to(torch.int32)
        t = ttnn.from_torch(host, dtype=dtype, layout=layout, device=self.mesh, memory_config=DRAM, mesh_mapper=mapper)
        pin(self.mesh, t)
        return t

    def _outputs(self, kind: str, params: tuple) -> list:
        key = (kind, params)
        hit = self._outs.get(key)
        if hit is not None:
            return hit
        R, U32, BF, RM, TL = self.R, ttnn.uint32, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
        if kind == "keep":
            outs = [
                self._alloc([self.sp, self.tp, R, 1], BF, TL, True),
                self._alloc([self.sp, self.tp, 1, 1], U32, RM, True),
            ]
        elif kind == "region":
            outs = [self._alloc([self.sp, self.tp, R, WINDOW], U32, RM, True)]
        elif kind == "ckeep":
            outs = [self._alloc([1, 1, int(params[0]), 1], BF, TL, False)]
        elif kind == "idx":
            ctopk, cand = int(params[4]), bool(params[5])
            outs = [self._alloc([self.sp, self.tp, 1, 1], U32, RM, True) for _ in range(GLUED_SEGS)]
            if _bsel(params):  # PB.BM: each pass's block counts
                outs += [self._alloc([self.sp, self.tp, 1, 1], U32, RM, True) for _ in range(GLUED_SEGS)]
            if cand:
                outs += [self._alloc([self.sp, self.tp, 1, 1], U32, RM, True) for _ in range(GLUED_SEGS)]
                outs += [self._alloc([self.sp, self.tp, 1, ctopk], BF, TL, True) for _ in range(GLUED_SEGS)]
            outs.append(self._alloc([self.sp, self.tp, 1, N_TABLES * TABLE_WORDS], U32, RM, True))
        elif kind == "srv":
            outs = [self._alloc([self.sp, self.tp, 1, int(params[0]) * self.W], U32, RM, True)]
        else:
            raise AssertionError(kind)
        self._outs[key] = outs
        return outs

    # ------------------------------------------------------------------ programs
    def _section(self, kind: str, params: tuple, nout: int, first_out: int, first_val: int) -> list:
        """NC.7: a derive section of the native plan (chunk_program_program_factory.cpp derive)."""
        a = (list(params) + [0] * 6)[:6]
        cand = kind == "idx" and bool(params[5])
        bsel = kind == "idx" and _bsel(params)
        nc = REGION_CORES if kind == "region" else 1
        nvals = 1 if kind == "region" else GLUED_SEGS if kind == "srv" else 0
        fast = int(kind == "ckeep" and cwrite_fast())
        return [_CODE[kind], int(cand), int(bsel), fast, nc] + [int(x) for x in a] + [nout, first_out, nvals, first_val]

    def _run_native(self, okeys: list, values: list) -> None:
        """NC.7: the sections ``okeys`` ((kind, params) a section; region / srv: the one section, ``values`` its
        values) in one native program on this chunk's header."""
        from .page_copy import K_DERIVE, native_plan

        hdr_t, hoff = self.hdr
        io, secs, vals = [hdr_t], [], [int(hoff)]
        for kind, params in okeys:
            outs = self._outputs(kind, params)
            sec = self._section(kind, params if kind != "region" else (), len(outs), len(io), len(vals))
            secs.append(sec)
            io += outs
            if kind == "region":
                vals.append(int(values[0]))
            elif kind == "srv":
                vals += list(values) + [0] * (GLUED_SEGS - len(values))
        key = tuple(tuple(x) for x in secs)
        plan = self._nplans.get(key)
        if plan is None:
            ct = [self.chunk, self.sp, self.tp, self.R, self.block, self.align]
            if GLUED_SEGS != 6:  # PK8.1: the fork's option (segment slots, header bytes); 6: the program before
                ct += [GLUED_SEGS, 4 * HDR_WORDS]
            plan = self._nplans[key] = native_plan(self.mesh, K_DERIVE, ct, secs)
        ttnn.bringup.ds41.chunk_program(io, plan, vals, mesh_program=fabric_mesh())  # (OP.1)

    def run(self, kind: str, params: tuple = (), values: tuple = ()) -> list:
        """The outputs of ``kind`` for this chunk (made once a chunk per (kind, params, values))."""
        params, values = tuple(params), tuple(int(v) for v in values)
        okey = (kind, params if kind != "region" else (int(values[0]),))
        outs = self._outputs(*okey)
        if self._ran.get(okey) == values:  # (made this chunk with these values; another value set rewrites it)
            return outs
        assert self.hdr is not None, "glued_derive: no chunk header (Derive.begin)"
        self._run_native([okey], list(values))
        if kind in _VALUE_FREE and okey not in self._fused:  # (from the next chunk on: in the begin program)
            self._fused.append(okey)
            twin = _twin(okey)
            if twin is not None and twin not in self._fused:
                # (rule 20: a plain indexer's block pre-selection is a host decision on the chunk's key count
                # (indexer.use_block_select); registering both forms at once keeps the begin program's section
                # set, and so its program, the same when a long request crosses the threshold after warm-up)
                self._outputs(*twin)
                self._fused.append(twin)
        self._ran[okey] = values
        self.stats["runs"] += 1
        return outs

    def moe_span(self, real: int) -> dict | None:
        """PB.4's moe head span of this chunk (tt/packed_device.MoEPadSpan.span for a glued chunk: each SP row's rows
        up to its last real row; PB.9G: pad rows of a segment's last chip inside that prefix stay routed, row-local):
        None when every row is real (``real`` rows of the chunk's), else the zero start words and the derived end
        words."""
        if int(real) >= self.chunk:
            return None
        if getattr(self, "_zero", None) is None:
            self._zero = self._alloc([self.sp, self.tp, 1, 1], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, True)
        return dict(actual_start=self._zero, actual_end=self.run("keep")[1])


_BY: dict = {}


def derive(mesh, chunk: int, block: int, align: int) -> Derive:
    key = (id(mesh), int(chunk), int(block), int(align))
    hit = _BY.get(key)
    if hit is None or hit.mesh is not mesh:
        hit = _BY[key] = Derive(mesh, chunk, block, align)
    return hit
