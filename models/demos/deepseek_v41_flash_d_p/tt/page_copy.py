# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""POS_DYNAMIC=on (MB.2, OWNER 2026-11-20, rule 20: serving never rebuilds a program after warm-up).

``ttnn.slice`` keys its program on the slice's start and end (a new start: a new program), so every place the
single-request path picks rows by a per-chunk value (a chunk start's RoPE rows, a DeviceScalars value, a served slab's
(slot, layer) history rows, the history tail, the server-order row) built programs on fresh traffic (MB.1, DS41-347).
``page_copy`` moves the same bytes in ONE prepared program a (source, destination) geometry whose page offsets and
counts are per-run values (prepared value slots, the same on every chip): whole pages (a ROW_MAJOR tensor's page is one
row, a TILE tensor's one tile) read and written in order on a few cores, data movement only (PB.7C's, ported to
model_bringup by MB.2; MB.2's ``sp_stride`` option was dropped in PB.MB: its only users, the RoPE / compressed RoPE
rows, take PB.7C's GluedRows, one start being one glued piece).
One mechanism for both paths (PB.MB): the batching branch's PACKED_GLUED_DYNAMIC=on parts (``dyn``: a glued chunk's
layout-derived rows, served write slots / positions) and POS_DYNAMIC=on (``on``: the single-request path's per-chunk
starts) both go through this one ``page_copy``.

``IdsReorder`` (new): the engine's uint32 input (the server's row order, [SP, 1, W] a mesh row each, TP-replicated) ->
each chip's natural-order ids [1, W] for the embedding, ON THE DEVICE (one SP all_gather of the input + a one-core copy
kernel whose start class is a value slot): positions at or past ``valid`` and ids past the vocabulary become vocab - 1
(the host path's PAD clamp, tt/model._host_emb_ids). No second upload of the ids (the host keeps only its readback for
the engram hash, owner decision).

NC.7 (OWNER 2026-11-27, native C++ port series): PageCopy, IdsReorder and GluedIdsReorder run as the native C++ op
ttnn.chunk_program (ttnn/cpp/ttnn/operations/chunk_program: the same kernels, moved verbatim to device/kernels; the
constants of each instance made once into a plan). P1.8 (OWNER 2026-12-01): the Python prepared route is gone with
ttnn.bringup.prepare_program / run_prepared. CU.1 (OWNER 2026-12-02) removed the Python kernel strings and each class's
``_build`` descriptor (bringup/REMOVED.md); the native op carries the kernels."""

from __future__ import annotations

import ttnn

from .common import DRAM, SP_AXIS, TP_AXIS

NCORES = 4  # cores a chip (data movement only; a [NCORES, 1] row from (0, 0))
# NC.7: ttnn.chunk_program kinds (ttnn/cpp/ttnn/operations/chunk_program/device/chunk_program_device_operation_types.hpp)
K_PAGE_COPY, K_GLUED_ROWS, K_IDS, K_GLUED_IDS, K_DERIVE, K_OWNED, K_PAGE_MULTI = range(7)


def native_plan(mesh, kind: int, consts, groups=(), sems=()):
    """NC.7: the ttnn.chunk_program plan of one program instance (made once; its hash once)."""
    R, C = tuple(mesh.shape)
    return ttnn.bringup.chunk_program_plan(
        kind, int(R), int(C), [int(x) for x in consts], [[int(x) for x in g] for g in groups], [int(x) for x in sems]
    )


BATCH_BYTES = 16384  # L1 bytes of the pages read a NoC barrier
# the runtime-value parts (diagnostic: a test may drop one to find which one changes a result; all on).
# PACKED_GLUED_DYNAMIC=on (PB.7C) turns on GLUED_PARTS, POS_DYNAMIC=on (MB.2) POS_PARTS: one predicate (``dyn``) and
# one implementation a site for both (PB.MB): "rows" RoPE / compressed RoPE rows by start (GluedRows), "pick"
# DeviceScalars values, "pages" the server-order row and the window carry, "snap" the snapshot send's block pattern,
# "hist" the history pack / tail / gather (fixed row counts), "slab" a served slab's (slot, layer) rows, "replay" the
# compressor replay's rotation, "decode" the index-key decode's grid; "ranges", "lanes", "segwrite" are glued-only
GLUED_PARTS = {"ranges", "rows", "pick", "pages", "snap", "lanes", "segwrite", "hist"}
POS_PARTS = {"rows", "pick", "pages", "snap", "hist", "slab", "replay", "decode"}
DYN_PARTS = GLUED_PARTS | POS_PARTS


# the chunk running now (tt/packed_device.PackedChunk sets it): a fixed-lane chunk ("lanes") keeps PB.7B's programs
# (its layouts repeat by construction: 4 lanes of 2048 rows; the dynamic parts cost it ~3 ms of host and device on
# 4 x 2k, the 67k bar's case); glued and single-segment chunks (and PACKED=off) take the dynamic parts
KIND = ["any"]


def packed_now() -> bool:
    """P1.2 (OWNER 2026-11-30 Phase 1: the single-request path is model_bringup's): whether the chunk running now is a
    packed chunk (TtDS41Model.begin_packed .. end_packed: tt/packed_device.PackedChunk sets KIND, unbind resets it),
    whatever its segment count; False on the single-request path (prefill_chunk / begin_chunk). Read per call by the
    packed-only choices (MOE_HEAD_ORDER, MM_TUNED256, MHC_POST_V2_SINGLE, INDEXER_BLOCK_SELECT_MIN_PACKED)."""
    return KIND[0] != "any"


def on() -> bool:
    """POS_DYNAMIC=on (read per call: a call-time switch)."""
    from .settings import settings

    return settings.get("POS_DYNAMIC") == "on"


def fused() -> bool:
    """NATIVE_FUSIONS=on (NC.9; its only value since CU.1): the ids reorder in the embedding's reader, page copies into
    one destination in one program (``page_copy_many``)."""
    return True


def dyn(part: str) -> bool:
    """``part`` as runtime values: PACKED_GLUED_DYNAMIC=on (GLUED_PARTS) or POS_DYNAMIC=on (POS_PARTS), the part not
    dropped (DYN_PARTS), outside a fixed-lane chunk (fixed lanes keep PB.7B's programs: out of PB.MB's scope)."""
    from .settings import settings

    if part not in DYN_PARTS or KIND[0] == "lanes":
        return False
    return (part in POS_PARTS and on()) or (part in GLUED_PARTS and settings.get("PACKED_GLUED_DYNAMIC") == "on")


def _page_bytes(t: ttnn.Tensor) -> int:
    if t.layout == ttnn.TILE_LAYOUT:
        return int(ttnn.tile_size(t.dtype))
    return int(t.shape[-1]) * int(t.element_size())


class PageCopy:
    """One (source geometry, destination geometry) pair's prepared program (``page_copy``)."""

    def __init__(self, mesh, src: ttnn.Tensor, dst: ttnn.Tensor):
        self.mesh = mesh
        self.page = _page_bytes(src)
        assert self.page == _page_bytes(dst), (src.shape, dst.shape, src.dtype, dst.dtype)
        self.batch = max(1, BATCH_BYTES // (-(-self.page // 64) * 64))
        self._nplan = None  # NC.7: the native plan (made at the first call)

    def __call__(
        self, src: ttnn.Tensor, dst: ttnn.Tensor, s0: int, d0: int, n: int, nb: int = 1, ss: int = 0, ds: int = 0
    ) -> None:
        io = [src, dst]
        plan = getattr(self, "_nplan", None)  # (DS41-353: a held instance from before a reload has none)
        if plan is None:
            plan = self._nplan = native_plan(self.mesh, K_PAGE_COPY, [self.page, self.batch, NCORES])
        ttnn.bringup.chunk_program(io, plan, [int(s0), int(d0), int(n), int(nb), int(ss), int(ds)])


def _geo(t: ttnn.Tensor) -> tuple:
    """What a program built for ``t`` depends on: its TensorAccessor compile-time args (an interleaved tensor's do
    not hold its shape: one program for every row count; an ND-sharded one's hold its shard geometry), its page size,
    and (FIX.32, DS41-277) its shape when sharded."""
    sharded = t.memory_config().is_sharded()
    return (
        tuple(ttnn.TensorAccessorArgs(t).get_compile_time_args()),
        _page_bytes(t),
        tuple(int(x) for x in t.shape) if sharded else None,
    )


_BY: dict = {}  # (id(mesh), source geometry, destination geometry) -> (mesh, PageCopy)


def page_copy(
    src: ttnn.Tensor,
    dst: ttnn.Tensor,
    s0: int,
    d0: int,
    n: int,
    nb: int = 1,
    ss: int = 0,
    ds: int = 0,
) -> None:
    """dst's pages [d0 + b ds, d0 + b ds + n) <- src's pages [s0 + b ss, s0 + b ss + n) for blocks b < nb (one page
    size), every chip (nothing when n or nb is 0)."""
    mesh = src.device()
    key = (id(mesh), _geo(src), _geo(dst))
    hit = _BY.get(key)
    if hit is None or hit[0] is not mesh:
        hit = _BY[key] = (mesh, PageCopy(mesh, src, dst))
    if n > 0 and nb > 0:
        hit[1](src, dst, s0, d0, n, nb, ss, ds)


_MANY: dict = {}  # (id(mesh), segments, source geometry, destination geometry) -> (mesh, plan)


def page_copy_many(segs: list) -> None:
    """NC.9: ``page_copy(src, dst, s0, d0, n)`` of every segment (src, dst, s0, d0, n), in ONE ttnn.chunk_program
    (PAGE_MULTI: one page size; every source one accessor geometry, every destination one; destinations disjoint, no
    source a destination). The same bytes as the page copies one after the other; NATIVE_FUSIONS=off: those calls."""
    segs = [s for s in segs if int(s[4]) > 0]
    if not segs:
        return
    if len(segs) == 1 or not fused():
        for src, dst, s0, d0, n in segs:
            page_copy(src, dst, s0, d0, n)
        return
    src0, dst0 = segs[0][0], segs[0][1]
    mesh = src0.device()
    gs, gd = _geo(src0), _geo(dst0)
    if any(_geo(s[0]) != gs or _geo(s[1]) != gd for s in segs[1:]):  # (another geometry: one program can't take it)
        for src, dst, s0, d0, n in segs:
            page_copy(src, dst, s0, d0, n)
        return
    key = (id(mesh), len(segs), gs, gd)
    hit = _MANY.get(key)
    if hit is None or hit[0] is not mesh:
        page = _page_bytes(src0)
        assert page == _page_bytes(dst0), (src0.shape, dst0.shape, src0.dtype, dst0.dtype)
        batch = max(1, BATCH_BYTES // (-(-page // 64) * 64))
        hit = _MANY[key] = (mesh, native_plan(mesh, K_PAGE_MULTI, [page, batch, NCORES, len(segs)]))
    io, vals = [], []
    for src, dst, s0, d0, n in segs:
        io += [src, dst]
        vals += [int(s0), int(d0), int(n)]
    ttnn.bringup.chunk_program(io, hit[1], vals)


def pages_of(src: ttnn.Tensor, s0: int, n: int, shape: list) -> ttnn.Tensor:
    """A new interleaved DRAM tensor of ``shape`` (src's dtype / layout, n pages) holding src's pages [s0, s0 + n)."""
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), src.dtype, src.layout, src.device(), DRAM)
    page_copy(src, out, s0, 0, n)
    return out


# ------------------------------------------------------------------------------------- the engine's ids, reordered
class ServerIds:
    """NC.9 (NATIVE_FUSIONS=on): what ``model.reorder_ids`` hands ``model.embed``: the engine's input (not consumed),
    the chunk's start and valid rows; the embedding reads it in server order (``IdsReorder.embed``)."""

    __slots__ = ("inp", "start", "valid")

    def __init__(self, inp, start: int, valid: int):
        self.inp, self.start, self.valid = inp, int(start), int(valid)


class IdsReorder:
    """POS_DYNAMIC=on: the engine's device input -> each chip's natural-order embedding ids, on the device (module
    docstring). One gather output allocated at first use (load-time shaped), one prepared program for every start."""

    def __init__(self, mesh, chunk: int, vocab: int):
        self.mesh = mesh
        self.sp, self.tp = int(mesh.shape[SP_AXIS]), int(mesh.shape[TP_AXIS])
        self.chunk, self.w = int(chunk), int(chunk) // int(mesh.shape[SP_AXIS])
        assert self.w * self.sp == self.chunk and self.w % 32 == 0, (chunk, self.sp)
        self.vmax = int(vocab) - 1
        self._gat = None
        self._nplan = None  # NC.7: the native plan (made at the first call)

    def _gather(self, inp: ttnn.Tensor) -> ttnn.Tensor:
        from . import ccl

        if self.sp == 1:
            return inp
        if self._gat is None:
            self._gat = ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.sp, 1, self.w]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, DRAM
            )
            ccl._KEEP.add(id(self._gat))
        res = ccl.all_gather(inp, 0, SP_AXIS, out=self._gat)
        if res.buffer_address() != self._gat.buffer_address():  # (the stock fallback: a fresh tensor)
            return res
        return self._gat

    def embed(self, inp: ttnn.Tensor, start: int, valid: int, weight: ttnn.Tensor, **kw) -> ttnn.Tensor:
        """NC.9 (NATIVE_FUSIONS=on): ``ttnn.bringup.embedding(self(inp, start, valid), weight, **kw)`` in one program
        after the SP all-gather: the embedding's reader reads each natural unit where this class's kernel reads it
        (server_start / server_valid runtime values, clamp_max = vocab - 1). Same bytes, no ids tensor."""
        assert int(inp.shape[-1]) == self.w and inp.dtype == ttnn.uint32, (inp.shape, inp.dtype)
        src = self._gather(inp)
        e = ttnn.bringup.embedding(
            src,
            weight,
            server_start=int(start),
            server_valid=max(0, min(int(valid), self.chunk)),
            clamp_max=self.vmax,
            **kw,
        )
        if src is not self._gat and src is not inp:
            ttnn.deallocate(src)
        return e

    def __call__(self, inp: ttnn.Tensor, start: int, valid: int) -> ttnn.Tensor:
        """inp [SP, 1, W] uint32 (the engine's, a mesh row each; not consumed), the chunk at ``start`` with ``valid``
        computed positions -> [1, W] uint32 ROW_MAJOR DRAM a chip (a new tensor: the caller frees it)."""
        assert int(inp.shape[-1]) == self.w and inp.dtype == ttnn.uint32, (inp.shape, inp.dtype)
        src = self._gather(inp)
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, self.w]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, DRAM
        )
        io = [src, out]
        s = int(start)
        iu, cs = (s % self.w) // 32, (s // self.w) % self.sp
        vals = [iu, cs, max(0, min(int(valid), self.chunk))]
        plan = getattr(self, "_nplan", None)  # (DS41-353: a held instance from before a reload has none)
        if plan is None:
            plan = self._nplan = native_plan(self.mesh, K_IDS, [self.w // 32, self.sp, self.vmax])
        ttnn.bringup.chunk_program(io, plan, vals)
        if src is not self._gat and src is not inp:
            ttnn.deallocate(src)
        return out


# ----------------------------------------------------------------------- a glued chunk's engine ids, in model rows
class GluedIdsReorder:
    """PB.9X (OV-69): a glued chunk's engine input (uint32 [SP, 1, W + HDR_WORDS]: each mesh row's engine-order ids,
    segments back to back, then the chunk header, tt/packed_device.make_input) -> each chip's MODEL-row embedding ids
    [1, W] (segment k's computed rows [start, run_end) at model row lane_off(k), tt/packed.GluedChunk.model_ids), ON THE
    DEVICE: one SP all_gather of the input + a one-core kernel that derives every segment's engine / model offsets from
    the header (no per-chunk value from the host). Pad rows and ids past the vocabulary -> vocab - 1 (the host path's
    clamp, tt/model._host_emb_ids). One prepared program for every layout (a PREFILL_END value)."""

    def __init__(self, mesh, chunk: int, vocab: int, hdr: int, block: int, align: int = 0):
        self.mesh = mesh
        self.align = int(align)  # PB.9G: chip-aligned lanes (engine row = model row: no gather)
        self.sp, self.tp = int(mesh.shape[SP_AXIS]), int(mesh.shape[TP_AXIS])
        self.chunk, self.w = int(chunk), int(chunk) // int(mesh.shape[SP_AXIS])
        assert self.w * self.sp == self.chunk and self.w % 32 == 0, (chunk, self.sp)
        self.vmax, self.hdr, self.block = int(vocab) - 1, int(hdr), int(block)
        self._gat = None
        self._nplans = {}  # NC.7: cap -> the native plan

    def _gather(self, inp: ttnn.Tensor) -> ttnn.Tensor:
        from . import ccl

        if self.sp == 1:
            return inp
        if self._gat is None:
            self._gat = ttnn.allocate_tensor_on_device(
                ttnn.Shape([self.sp, 1, self.w + self.hdr]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, DRAM
            )
            ccl._KEEP.add(id(self._gat))
        res = ccl.all_gather(inp, 0, SP_AXIS, out=self._gat)
        if res.buffer_address() != self._gat.buffer_address():  # (the stock fallback: a fresh tensor)
            return res
        return self._gat

    def __call__(self, inp: ttnn.Tensor, cap: bool) -> ttnn.Tensor:
        """inp [SP, 1, W + HDR] uint32 (the engine's, a mesh row each; not consumed) -> [1, W] uint32 ROW_MAJOR DRAM a
        chip (a new tensor: the caller frees it)."""
        assert int(inp.shape[-1]) == self.w + self.hdr and inp.dtype == ttnn.uint32, (inp.shape, inp.dtype)
        src = inp if self.align else self._gather(inp)
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, self.w]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, DRAM
        )
        io = [src, out]
        if getattr(self, "_nplans", None) is None:  # (DS41-353: a held instance from before a reload)
            self._nplans = {}
        plan = self._nplans.get(bool(cap))
        if plan is None:
            ct = [self.w, self.sp, self.vmax, self.hdr, self.block, int(bool(cap)), self.align]
            from .packed import GLUED_MAX

            if GLUED_MAX != 6:  # PK8.1: the fork's option (segment slots); 6: the program before
                ct.append(GLUED_MAX)
            plan = self._nplans[bool(cap)] = native_plan(self.mesh, K_GLUED_IDS, ct)
        ttnn.bringup.chunk_program(io, plan, [])
        if src is not self._gat and src is not inp:
            ttnn.deallocate(src)
        return out
