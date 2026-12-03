# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""The model's cross-chip collectives (CCL_IMPL=fabric_bf16, P.5 / P.6: the only path since CU.1):

    all_gather  ttnn.bringup.ds41.high_bw_all_gather (``hbag``: the stock op's fork, NB.1 send_noc; the link-rate
            program of #61387; preallocated output, caller-owned L1_SMALL semaphores) where its
            contract fits (`_fits`), else ttnn.all_gather (a ROW_MAJOR gather of the innermost dim, a non-DRAM-
            interleaved input, a TILE gather of a dim that is not tile-aligned; its composite path on the capped grid).
    tp_sum / sum_rows  the TP partial sums (Marko Staletovic's GLM-5.3 choice, glm53_flash_d_p/tt/common.py:
            scatter_rows): typecast to bf16 (or written bf16 by the producer, partial_dtype) and reduced by the
            bring-up fork ttnn.bringup.ds41.fabric_reduce_scatter's default FPU add (bf16 in, bf16 out); tp_sum = a reduce-scatter by column
            blocks + an all_gather of the columns (TP_SUM_BLOCKS=rows: row blocks, DS41-128); sum_rows = the row
            blocks only. Lossy: one bf16 rounding of each partial and of the sum. The sums the fork does not take
            (norm sum of squares [S/SP, 1], [S/SP, 32] rows over TP > 1 with column blocks) are the exact fp32
            gather_add (all_gather on dim 1 + the TP slices added in mesh-column order on the SFPU, K-30). tp_sum(
            exact=True) (the engram gate partials of a column-split engram_add, the component harness's): never the
            bf16 reduce-scatter; the fork's exact_fp32_add reduce-scatter (each add one IEEE fp32 rounding on the SFPU)
            where it fits (TP_SUM_BLOCKS=rows), else gather_add.

Not on the fabric ops: the head <-> seq all_to_all (ttnn.experimental.all_to_all_async_generic; no bring-up fork)."""

from __future__ import annotations

import ttnn

from .cores import sub_cores, sub_cores_tiled, to_rm, to_tile
from .settings import settings

TP_AXIS = 1
DRAM = ttnn.DRAM_MEMORY_CONFIG
AG_LINKS = None  # high_bw_all_gather: every link reported usable on the axis (2x2 BH: 4; vs 2 links 1.4-2x faster)

_SEMS: dict = {}
_RS_LINKS: dict = {}


_DEALLOC = [ttnn.deallocate]

HBAG_STATS = {"region": 0, "serial": 0}  # (diagnostic) hbag calls since load: on a gather sub-device or not
_HBAG_SEEN: set = set()


def hbag(t: ttnn.Tensor, dim: int, out: ttnn.Tensor, **kw) -> ttnn.Tensor:
    """Every high_bw_all_gather of the model: ttnn.bringup.ds41.high_bw_all_gather(t, dim, out, **kw). A call on a
    gather sub-device (``sub_core_grids`` given: tt/gather_hide.Split's column 11 on the Galaxy) sends and writes on
    the NoC of HBAG_SEND_NOC (NB.1, read per call; the readers on the other NoC); every other call keeps the stock
    NoCs. Bit-identical either way (a data move on another route)."""
    kind = "region" if kw.get("sub_core_grids") is not None else "serial"
    HBAG_STATS[kind] += 1
    if kind == "region" and settings.get("HBAG_SEND_NOC") == "noc0":
        kw["send_noc"] = 0
    if (kind, kw.get("send_noc", 1)) not in _HBAG_SEEN:  # (diagnostic, once a process, kind and NoC)
        _HBAG_SEEN.add((kind, kw.get("send_noc", 1)))
        from loguru import logger

        logger.info(f"[NB.1] first high_bw_all_gather call of kind {kind} (send_noc {kw.get('send_noc', 1)})")
    return ttnn.bringup.ds41.high_bw_all_gather(t, dim, out, **kw)


_PINNED: set = set()  # EXPERTS_XG_PINNED: buffer addresses of persistent tensors dealloc leaves alone


_SITES: dict = {}  # HOST_ALLOC=on (P.15): id(mesh) -> (mesh, {(site, shape, dtype, layout): load-time output})
_PINS: dict = {}  # id(mesh) -> (mesh, [the load-time tensors pinned on it]: held, so their ids stay theirs)
_KEEP: set = set()  # HOST_ALLOC=on: id() of those tensors (one set lookup in dealloc, no buffer query)
SITE_MISSES: dict = {}  # site -> gathers whose output spec had no load-time buffer (allocated as before; diagnostic)


def pin(mesh, t: ttnn.Tensor) -> None:
    """A persistent tensor of ``mesh`` that ``dealloc`` leaves alone (HOST_ALLOC's load-time outputs). Callers hand
    this very object on (never a new wrapper of its buffer: DS41-149)."""
    hit = _PINS.get(id(mesh))
    if hit is None or hit[0] is not mesh:
        if hit is not None:  # (a closed mesh's entry: its tensors are no longer kept)
            _KEEP.difference_update(id(x) for x in hit[1])
        hit = _PINS[id(mesh)] = (mesh, [])
    hit[1].append(t)
    _KEEP.add(id(t))


def reserve(mesh, site: str, shape, dtype, layout) -> ttnn.Tensor:
    """Load time (HOST_ALLOC=on, tt/host_alloc.reserve_sites): the persistent DRAM output of ``site``'s gathers whose
    output is ``shape`` / ``dtype`` / ``layout`` (``all_gather(site=)`` writes it; never freed)."""
    hit = _SITES.get(id(mesh))
    if hit is None or hit[0] is not mesh:
        hit = _SITES[id(mesh)] = (mesh, {})
    key = (site, tuple(int(d) for d in shape), dtype, layout)
    t = hit[1].get(key)
    if t is None:
        t = hit[1][key] = ttnn.allocate_tensor_on_device(ttnn.Shape(list(key[1])), dtype, layout, mesh, DRAM)
        pin(mesh, t)
    return t


def _site_out(mesh, site: str, shape, dtype, layout):
    hit = _SITES.get(id(mesh))
    if hit is None or hit[0] is not mesh:
        return None
    t = hit[1].get((site, tuple(shape), dtype, layout))
    if t is None:
        SITE_MISSES[site] = SITE_MISSES.get(site, 0) + 1
    return t


def dealloc(t: ttnn.Tensor) -> None:
    """dealloc(t); GLUE_FOLD=on (P.19, set by ``configure`` at model load): the binding itself, without
    ttnn's FastOperation wrapper (its config reads, graph-capture check and try / except: ~1.3 us of ~6 us a call,
    ~1000 calls a chunk). The bring-up profiler's op sequences then skip these calls on both of its runs alike."""
    if id(t) in _KEEP:  # HOST_ALLOC=on (P.15): a load-time output
        return
    if _PINNED and t.is_allocated() and t.buffer_address() in _PINNED:
        return
    _DEALLOC[0](t)


def configure() -> None:
    """Model load: ``dealloc`` through the binding (GLUE_FOLD, P.19)."""
    _DEALLOC[0] = ttnn._ttnn.operations.core.deallocate


def glue_fold() -> bool:
    """GLUE_FOLD (P.19), the only path since CU.1. Read only by tt/moe_block_v2_adapter.py (MoE code, left as is)."""
    return True


def partial_dtype(mesh) -> ttnn.DataType:
    """The dtype a producer writes a TP partial in when the sum is tp_sum's / sum_rows' reduce-scatter: bf16 on a
    split TP axis (the producer's packer rounds its fp32 DEST to bf16 once, the rounding the typecast would do,
    without the typecast's DRAM round trip: [1024, 5120] 0.071 ms), else fp32."""
    return ttnn.bfloat16 if mesh.shape[TP_AXIS] > 1 else ttnn.float32


def _rs_bf16(mesh, t: ttnn.Tensor, dim: int) -> ttnn.Tensor:
    """fp32 or bf16 partials ``t`` -> bf16 (typecast when fp32) -> fabric_reduce_scatter with its default FPU add
    (bf16 output, as GLM-5.3's scatter_rows). Does not consume ``t``."""
    tb = (
        t
        if t.dtype == ttnn.bfloat16
        else ttnn.typecast(t, ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores_tiled(t))
    )
    out = ttnn.bringup.ds41.fabric_reduce_scatter(
        tb,
        cluster_axis=TP_AXIS,
        num_links=rs_links(mesh),
        dim=dim,
    )
    if tb is not t:
        dealloc(tb)
    return out


def _exact_input(t: ttnn.Tensor) -> ttnn.Tensor:
    """A bf16 partial (partial_dtype) on a path that sums exactly: typecast to fp32 (exact). Returns ``t`` itself
    when it is fp32; the caller frees what it got only when it is not ``t``."""
    return (
        t
        if t.dtype == ttnn.float32
        else ttnn.typecast(t, ttnn.float32, memory_config=DRAM, sub_core_grids=sub_cores_tiled(t))
    )


def _to_fp32(t: ttnn.Tensor) -> ttnn.Tensor:
    """bf16 -> fp32 (exact), consuming ``t``: the consumers of the sums take fp32."""
    out = ttnn.typecast(t, ttnn.float32, memory_config=DRAM, sub_core_grids=sub_cores_tiled(t))
    dealloc(t)
    return out


def _sems(mesh, axis: int):
    """high_bw_all_gather's caller-owned semaphores (zero, left zero by every call; L1_SMALL, which the spec's
    device_params reserve): one (ready, data_valid) pair per mesh AXIS, the whole worker grid. Never one pair for both
    axes (DS41-216): the op's link workers of a TP gather and of an SP gather share cores (22 of 32 chips of the 8x4),
    and its counters are plain counts at one L1 address, so a neighbour's started / shard-landed increment for the
    next gather on the other axis is taken by the running one: its fence opens early (a sender writes a peer's output
    before the peer started the call, while the peer's earlier ops still own those bytes) and the output keeps wrong
    rows, whole TP columns after the SP gather (tests/test_gather_stress.py hb_shared vs hb_axis). The fence is sound
    only for calls that use the counters in the same roles: one ring geometry (one axis) a pair."""
    hit = _SEMS.get((id(mesh), axis))
    if hit is None or hit[0] is not mesh:
        g = mesh.compute_with_storage_grid_size()
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
        sems = [ttnn.create_global_semaphore(mesh, crs, 0, ttnn.BufferType.L1_SMALL) for _ in range(2)]
        hit = _SEMS[(id(mesh), axis)] = (mesh, sems)
    return hit[1]


def rs_links(mesh, axis: int = TP_AXIS) -> int:
    """fabric_reduce_scatter's link count on ``axis``: the fewest usable fabric links between any two neighbours of
    the axis (read from the mesh, so it fits every box), capped at half the DRAM banks (the op gives each link two
    final cores with a bank set each). 2x2 BH: 4 links ([1024, 5120] fp32 dim 3: 0.150 ms vs 0.235 at 2)."""
    hit = _RS_LINKS.get((id(mesh), axis))
    if hit is not None and hit[0] is mesh:
        return hit[1]
    rows, cols = tuple(mesh.shape)
    node = lambda r, c: mesh.get_fabric_node_id(ttnn.MeshCoordinate(r, c))  # noqa: E731
    pairs = [((r, c), (r, c + 1)) for r in range(rows) for c in range(cols - 1)] if axis == 1 else []
    pairs += [((r, c), (r + 1, c)) for r in range(rows - 1) for c in range(cols)] if axis == 0 else []
    found = min(
        min(
            len(ttnn.get_forwarding_link_indices(mesh, node(*a), node(*b))),
            len(ttnn.get_forwarding_link_indices(mesh, node(*b), node(*a))),
        )
        for a, b in pairs
    )
    banks = mesh.dram_grid_size()
    links = max(1, min(found, banks.x * banks.y // 2))
    _RS_LINKS[(id(mesh), axis)] = (mesh, links)
    return links


def setup(mesh) -> None:
    """Load time (agent rule 5): high_bw_all_gather's semaphores and fabric_reduce_scatter's plan and counters on the TP
    axis (the partial sums' axis), so that no forward pass creates a semaphore or synchronizes the mesh.
    Idempotent."""
    for axis in range(len(tuple(mesh.shape))):  # (one pair per axis, DS41-216)
        if mesh.shape[axis] > 1:
            _sems(mesh, axis)
    if mesh.shape[TP_AXIS] > 1:  # the partial sums reduce over the TP axis only
        ttnn.bringup.ds41.fabric_reduce_scatter_prepare(mesh, cluster_axis=TP_AXIS, num_links=rs_links(mesh))


def _fits(t: ttnn.Tensor, dim: int) -> bool:
    """high_bw_all_gather's contract: DRAM interleaved input; a ROW_MAJOR gather never along
    the innermost dim; a TILE gather of the last two dims only when that dim is tile-aligned (the output is
    preallocated at G x the padded size)."""
    mc = t.memory_config()
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return False
    rank = len(t.shape)
    d = dim % rank
    if t.layout == ttnn.ROW_MAJOR_LAYOUT:
        return d != rank - 1
    if t.layout != ttnn.TILE_LAYOUT:
        return False
    return d < rank - 2 or t.shape[d] % 32 == 0


def all_gather(
    t: ttnn.Tensor, dim: int, cluster_axis: int, out: ttnn.Tensor | None = None, site: str | None = None
) -> ttnn.Tensor:
    """ttnn.all_gather(t, dim, cluster_axis) into DRAM (a data move, exact), on ttnn.bringup.ds41.high_bw_all_gather
    when its contract fits. Does not consume ``t``. ``site`` (HOST_ALLOC=on, P.15): the site's load-time output when one
    was reserved for this output spec (``reserve``; the result is then that buffer, which ``dealloc`` skips)."""
    mesh = t.device()
    if not _fits(t, dim):
        if _composite_uncapped(t, dim):  # (P.73, DS41-289: stock's composite would run on 120 cores)
            return _composite_capped(t, dim, cluster_axis)
        return ttnn.all_gather(t, dim=dim, cluster_axis=cluster_axis, memory_config=DRAM)
    g = mesh.shape[cluster_axis]
    shape = list(t.shape)
    shape[dim % len(shape)] *= g
    if out is None and site is not None and _SITES:
        out = _site_out(mesh, site, shape, t.dtype, t.layout)
    if out is None:  # (EXPERTS_XG_PINNED: the caller's persistent output)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), t.dtype, t.layout, mesh, DRAM)
    s0, s1 = _sems(mesh, cluster_axis)  # (the axis's own pair: DS41-216)
    res = hbag(t, dim, out, cluster_axis=cluster_axis, num_links=AG_LINKS, ready_semaphore=s0, data_valid_semaphore=s1)
    # (a load-time output: the op returns a new wrapper of its buffer (DS41-149); hand back the kept object itself)
    return out if site is not None and id(out) in _KEEP else res


def _composite_uncapped(t: ttnn.Tensor, dim: int) -> bool:
    """ttnn.all_gather would take its composite path (a TILE gather of a dim that is not tile-aligned,
    all_gather.cpp use_composite_all_gather), which ignores sub_core_grids, on a capped mesh (rule 18)."""
    rank = len(t.shape)
    d = dim % rank
    return (
        sub_cores(t) is not None
        and t.layout == ttnn.TILE_LAYOUT
        and d >= rank - 2
        and int(t.shape[d]) % 32 != 0
        and not t.memory_config().is_sharded()
    )


def _composite_capped(t: ttnn.Tensor, dim: int, cluster_axis: int) -> ttnn.Tensor:
    """Stock's composite all_gather (composite_common.cpp composite_all_gather: all_broadcast with its default links /
    topology, then ttnn.concat, whose massaged path untilizes each TILE piece, concats ROW_MAJOR and re-tilizes with
    zero padding) with every step after the broadcast on the capped grid (P.73, DS41-289): the same pieces, rows and
    tiles. Does not consume ``t``."""
    pieces = ttnn.all_broadcast(t, cluster_axis=cluster_axis, memory_config=DRAM, num_links=None, topology=None)
    rms = [to_rm(p, memory_config=DRAM) for p in pieces]
    for p in pieces:
        dealloc(p)
    cat = ttnn.concat(rms, dim=dim, memory_config=DRAM, sub_core_grids=sub_cores(t))
    for r in rms:
        dealloc(r)
    out = to_tile(cat, memory_config=DRAM)
    dealloc(cat)
    return out


def _gather_add(mesh, t: ttnn.Tensor) -> ttnn.Tensor:
    """The exact sum over the TP axis, replicated: all_gather on dim 1 -> [1, TP, R, W], then the TP slices added in
    mesh-column order on the SFPU (K-30). Does not consume ``t``."""
    tp = mesh.shape[TP_AXIS]
    r, w = t.shape[-2], t.shape[-1]
    g = all_gather(t, 1, TP_AXIS)
    acc = ttnn.slice(g, [0, 0, 0, 0], [1, 1, r, w], sub_core_grids=sub_cores(g))
    for c in range(1, tp):
        part = ttnn.slice(g, [0, c, 0, 0], [1, c + 1, r, w], sub_core_grids=sub_cores(g))
        nxt = ttnn.add(acc, part, dtype=ttnn.float32, memory_config=DRAM, sub_core_grids=sub_cores(acc))
        dealloc(acc)
        dealloc(part)
        acc = nxt
    dealloc(g)
    return acc


def _rs_ok(t: ttnn.Tensor, dim: int, g: int) -> bool:
    s = list(t.shape)
    mc = t.memory_config()
    ok_dtype = t.dtype in (ttnn.float32, ttnn.bfloat16)
    if t.layout != ttnn.TILE_LAYOUT or not ok_dtype or s[0] != 1 or s[1] != 1:
        return False
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return False
    if s[2] % 32 or s[3] % 32:  # the fork checks a TILE input is tile-aligned (logical == padded)
        return False
    if dim == 2:
        return s[2] % (32 * g) == 0
    return s[3] % (32 * g) == 0


def tp_sum(mesh, t: ttnn.Tensor, exact: bool = False, fp32: bool = True) -> ttnn.Tensor:
    """The exact fp32 sum of ``t`` ([1, 1, R, W] fp32 TILE) over the TP axis, replicated on every chip of the row,
    bit-identical across them. Does not consume ``t``. fabric_reduce_scatter of column blocks (TP_SUM_BLOCKS=rows:
    row blocks) -> high_bw_all_gather; the RS (FPU add) and the gather in bf16 (P.6), the result typecast to fp32;
    ``t`` may be bf16 (partial_dtype). When the split dim is not a multiple of 32 TP (the norms' [S/SP, 1] sum of
    squares, the [S/SP, 32] mHC row): _gather_add (mesh-column order). Column blocks or the gather: every row adds in
    the same order wherever the chunk starts (DS41-128). ``exact`` (an fp32 ``t``; the engram gate partials of a
    column-split engram_add): never the bf16 RS; the exact fp32 RS (exact_fp32_add, SFPU) + an fp32 gather.
    ``fp32`` False (BF16_ACTIVATIONS, P.20): the bf16 result as it is (no typecast back; the consumer reads bf16);
    the other paths return fp32 either way."""
    tp = mesh.shape[TP_AXIS]
    # TP_SUM_BLOCKS=cols (K.1, DS41-128): column blocks, so a row's add order never depends on its row in the chunk
    dim = 3 if settings.get("TP_SUM_BLOCKS") == "cols" else 2
    if not _rs_ok(t, dim, tp):
        tf = _exact_input(t)
        out = _gather_add(mesh, tf)
        if tf is not t:
            dealloc(tf)
        return out
    if not exact:  # RS and gather in bf16, back to fp32 (P.6)
        part = _rs_bf16(mesh, t, dim)
        out = all_gather(part, dim, TP_AXIS)
        dealloc(part)
        return _to_fp32(out) if fp32 else out
    part = ttnn.bringup.ds41.fabric_reduce_scatter(
        t,
        cluster_axis=TP_AXIS,
        num_links=rs_links(mesh),
        dim=dim,
        exact_fp32_add=True,
    )
    out = all_gather(part, dim, TP_AXIS)
    dealloc(part)
    return out


def sum_rows(mesh, t: ttnn.Tensor) -> ttnn.Tensor | None:
    """INDEXER_GLUE=on (P.16): the sum of ``t`` ([1, 1, R, W] TILE partials) over the TP axis, only the chip's row
    block [1, 1, R/TP, W] (mesh column c: rows [c R/TP, (c+1) R/TP), what tp_sum + mesh_partition(dim 2) keep): ONE
    bf16 fabric_reduce_scatter (FPU add) by row blocks of bf16 / fp32 partials, bf16 out, the same values tp_sum's
    bf16 path gathers; no row gather. None when the fork does not fit (untiled rows): the caller takes tp_sum +
    mesh_partition. Does not consume ``t``."""
    tp = mesh.shape[TP_AXIS]
    if tp == 1 or not _rs_ok(t, 2, tp):
        return None
    return _rs_bf16(mesh, t, 2)
