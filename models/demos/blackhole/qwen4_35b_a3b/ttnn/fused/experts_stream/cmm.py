# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Pass 2 of the custom_mm audit: the Qwen4 routed experts for SHORT activation tiles (M = rows <= 8) as TWO programs, no routing phase:
gate|up (``GateUpStreamCmm``: custom_mm + SFPU-only SwiGLU epilogue, kernels ``xg_cmm_*``) and down (``DownStreamCmm``: custom_mm, expert-outer
accumulation in DEST, kernels ``xd_cmm_*``), both fed by the same ids page [A, e_0 ..] (``stream_routing``) and streaming the bank-local
column-major BFP4 weights (``gate_up_layout`` / ``down_layout``).  Host-side only so far (simulator); the first silicon run needs audit 2
(``AUDIT_REQUEST_CUSTOM_MM_2.md``).

Layouts (all short tiles = ``rows * 64`` B: face 0 [rows, 16] | face 1 [rows, 16]):
  x      bf16 TILE [32, K] DRAM (standard 32 x 32 tiles; rows >= ``rows`` are never read: the writer gathers two ``rows * 32`` B pieces per k-tile)
  act    bf16 ROW_MAJOR [MAX_ACTIVE * I/32, rows * 32]: page j * I/32 + c = tile c of expert slot j (``act_tensor``)
  out    bf16 ROW_MAJOR [H/32, rows * 32]: page c = output tile column c (``out_tensor``); ``short_pages_to_rows`` turns it into [rows, H]
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import (
    BFP4_TILE_BYTES,
    IDS_PAGE_BYTES,
    KERNEL_DIR,
    MAX_ACTIVE,
    TILE,
    _BankStreamOp,
    _page_bytes,
)

ACT_DTYPE = (
    ttnn.bfloat16
)  # audit-2 G5: ONE definition of the activation / shared-partial / block-output data format (the xd dest-reuse add needs cb_sh == cb_act)
XG_BUFS_DEFAULT = 3  # xg_reader.cpp: the ring depth (in k-blocks of kt tiles) when the XG_BUFS define is absent

RG_ROWS = 32  # K-M: 32 live rows = 4 row blocks of 8, one core per block, weights multicast from one reader per group (``rg_mc.h``)
RG_GROUP = RG_ROWS // 8
ROWS_OK = (
    2,
    4,
    8,
    16,
    RG_ROWS,
)  # rows = 1: the x gather's second face piece (32 B) is not 64 B aligned to its L1 slot (sim UndefinedBehavior in noc_cmd_ctrl: read alignment)


ROUTE_PAGE_BYTES = (
    1536  # xs_route.h kPageBytes: the ids page + the raw idx / score rows + the rank table of the device-side decode
)


def _geom(rows: int):
    """live rows -> (tile height ROWS, row blocks NBLK): 16 rows = 2 blocks of the 8-row short tile (K2a-2)."""
    return (rows, 1) if rows <= 8 else (8, rows // 8)


def _check_route_page():
    """audit F2: the scratch page the kernels assume (xs_route.h kPageBytes) is the CB page size here: one source (the define XS_ROUTE_PAGE_BYTES), checked once at import."""
    import re

    m = re.search(r"kPageBytes\s*=\s*(\d+)", (KERNEL_DIR / "xs_route.h").read_text())
    assert (
        m and int(m.group(1)) == ROUTE_PAGE_BYTES
    ), f"xs_route.h kPageBytes {m and m.group(1)} != cmm.py ROUTE_PAGE_BYTES {ROUTE_PAGE_BYTES}"


_check_route_page()


def _defines(
    rows: int,
    experts: int,
    route: "Route | None" = None,
    trim_k: int = 0,
    shared: bool = False,
    nblk: int = 1,
    bufs=0,
    rg: int = 0,
):
    """ROWS, the active-count clamp and the expert-id clamp (audit 2 E4: an id >= XS_E_LOCAL reads expert 0 with a zero scale);
    XS_ROUTE_DEV with a ``route`` (the ids / scale rows are decoded on device from moe_front's idx / scores shards), XS_TRIM_K (the tail's
    trim of the kept scores, route only), XD_SHARED (the down program adds the shared partial and writes the full [1,1,32,H] tile).
    """
    d = [("ROWS", str(rows)), ("XS_MAX_ACTIVE", str(MAX_ACTIVE)), ("XS_E_LOCAL", str(experts))]
    if nblk > 1:
        d.append(("NBLK", str(nblk)))
    if (
        rg
    ):  # K-M row group: the kernels compute ONE block (NBLK absent = 1) of the rg blocks of the route / act / out layouts
        d.append(("RG_BLOCKS", str(rg)))
    if bufs:
        d.append(("XG_BUFS", str(bufs)))
    if route:
        d.append(("XS_ROUTE_DEV", "1"))
        d.append(("XS_ROUTE_PAGE_BYTES", str(ROUTE_PAGE_BYTES)))
        if trim_k:
            d.append(("XS_TRIM_K", str(trim_k)))
    if shared:
        d.append(("XD_SHARED", "1"))
    return d


def _check_xg_rings(defs, nblk: int, kt: int, w_pages: int, sc_pages: int):
    """audit-2 G2: the two ring invariants the xg kernels rely on implicitly. With NBLK > 1 the compute waits / pops 2 * kt weight tiles per (gate, up)
    pair and reads the second block at +kt, so the ring depth XG_BUFS must be even (an odd depth straddles the ring end: silent wrong act); the compute
    waits / pops NBLK score tiles per expert, so cb_sc holds a multiple of NBLK. The define and the CB size must be the same number.
    """
    xb = dict(defs).get("XG_BUFS")
    bufs = int(xb) if xb else XG_BUFS_DEFAULT
    assert w_pages == bufs * kt, f"xg cb_w holds {w_pages} tiles != XG_BUFS {bufs} x kt {kt}"
    assert nblk == 1 or bufs % 2 == 0, f"xg: NBLK {nblk} > 1 needs an even XG_BUFS, got {bufs}"
    assert (
        sc_pages >= nblk and sc_pages % nblk == 0
    ), f"xg cb_sc holds {sc_pages} tiles: not a positive multiple of NBLK {nblk}"


def _check_dest_reuse_cbs(cb_act, cb_sh):
    """audit-2 G5: xd adds the shared partial with a dest-reuse add that does NOT reconfigure the unpacker formats (they were programmed once by
    custom_mm_block_init from cb_act): cb_sh must have cb_act's page size and tile shape (the data format is the one variable ACT_DTYPE, used for
    both CBs and for the act / shared tensor checks; the binding does not expose a CB descriptor's data format for a comparison).
    """
    fa, fs = cb_act.format_descriptors[0], cb_sh.format_descriptors[0]
    assert (fa.page_size, fa.tile.height, fa.tile.width) == (
        fs.page_size,
        fs.tile.height,
        fs.tile.width,
    ), "xd: cb_sh must match cb_act (page size, tile shape): the dest-reuse add does not reconfigure the unpacker"


def _check_trim_route(trim_k: int, route, scores_pretrimmed: bool):
    """audit-2 G3: XS_TRIM_K is only emitted with a Route (the device-side fill of the scores). A trim without a route would silently apply NO trim, and a
    host-built scores tensor that already carries the trim must not meet a device-side trim (double trim): the caller states which one it is.
    """
    assert trim_k >= 0, f"trim_k {trim_k} < 0: the device formula matches the tail's only for TRIM >= 1 (audit-2 G4)"
    if route is None:
        assert trim_k == 0 or scores_pretrimmed, (
            f"trim_k {trim_k} without a route: the host-routed call applies no trim; pass scores_pretrimmed=True "
            "when the scores tensor already carries it"
        )
    else:
        assert not scores_pretrimmed, "scores_pretrimmed with a route: the device-side routing would trim twice"


def _check_route(route: "Route", rows: int, experts: int):
    """audit F4 / F5: the kernels read the first ``rows`` rows of both shards (a shard with fewer rows would be read past its end) and the active set is
    bounded by the local experts, which must fit the clamp / the scale rows."""
    for n, t in (("idx", route.idx), ("scores", route.scores)):
        assert t.shape[-2] >= rows, f"route.{n}: {t.shape[-2]} rows < the {rows} live rows the kernels read"
    assert experts <= MAX_ACTIVE, f"local experts {experts} > MAX_ACTIVE {MAX_ACTIVE} (the clamp would fire)"


@dataclass(frozen=True)
class Route:
    """K2a R-A1: where the device finds the routing. ``idx`` [1, T, 8] uint16 and ``scores`` [1, T, 8] bf16: one-core L1 shards of the
    SAME core (moe_front's ``idx_l1`` / ``scores_l1``), row-major; the kernels read the first ``rows`` rows. ``local_lo`` = the first
    global expert id of this chip's slice (the slice is contiguous). The host ids / scores tensors of the call are then unused.
    """

    idx: object
    scores: object
    local_lo: int
    drain_x: int
    drain_y: int

    @property
    def tensors(self):
        return [self.idx, self.scores]


def per_device_local_lo():
    """The per-device first owned expert (mesh column order) of a multi-device mesh, or None (SPMD: one program for every device).  One source of truth with
    ``experts_tail`` (``ttnn/mesh_slices.py`` sets it for both)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_tail as et

    return et.PER_DEVICE_LOCAL_LO


def _check_uniform_devices(mesh):
    """F3: everything a program bakes in besides ``local_lo`` must be the same on every device of the mesh: the DRAM-bank -> reader-core assignment of
    ``bank_workers`` (taken from device column 0) and the NoC coordinates of a logical core (the drain core of the Route).  Fails CLOSED when the host API
    cannot tell."""
    n = mesh.get_num_devices()
    ref = None
    for col in range(n):
        a = mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0, ttnn.MeshCoordinate(0, col))
        cur = {b: (int(c.x), int(c.y)) for b, c in a.items()}
        assert (
            ref is None or cur == ref
        ), f"DRAM-bank reader cores of device column {col} differ from column 0: {cur} vs {ref}"
        ref = cur


def _launch(io, build, route):
    """One program (SPMD) when there is no Route or no per-device list; otherwise ONE program per device column that differs from the others only in the
    ``local_lo`` runtime args (``build(route)`` is called once per column with the Route's ``local_lo`` replaced)."""
    los = per_device_local_lo()
    if route is None or los is None:
        return ttnn.generic_op(io, build(route))
    mpd = ttnn.MeshProgramDescriptor()
    for col, lo in enumerate(los):  # mesh (1, N): device column col holds the experts [lo, lo + local_experts)
        m = ttnn.MeshCoordinate(0, col)
        mpd[ttnn.MeshCoordinateRange(m, m)] = build(dataclasses.replace(route, local_lo=lo))
    return ttnn.generic_op(io, mpd)


def make_route(mesh, idx_l1, scores_l1, local_lo: int) -> Route:
    """Check the two shards (dtype, layout, one common core, 16 B rows) and take the drain core's NoC coordinates from the host API."""
    # audit F3: local_lo is a runtime arg of every core: on a mesh of more than one device each device needs ITS slice's first expert, i.e. one program
    # per device (MeshProgramDescriptor, ``_launch``) with ``experts_tail.PER_DEVICE_LOCAL_LO`` (set by ``ttnn/mesh_slices.py``, mesh column order); the
    # Route's ``local_lo`` is then column 0's. Without that list a multi-device mesh would decode the wrong experts on 3 of 4 chips (silently): refuse.
    ndev = mesh.get_num_devices()
    if ndev == 1:
        assert per_device_local_lo() is None or len(per_device_local_lo()) == 1, per_device_local_lo()
    else:
        los = per_device_local_lo()
        assert (
            los is not None and len(los) == ndev
        ), f"a Route on a mesh of {ndev} devices needs experts_tail.PER_DEVICE_LOCAL_LO (one first-expert id per device column), got {los}"
        assert local_lo == los[0], f"Route local_lo {local_lo} != device column 0's {los[0]}"
        assert len(set(los)) == ndev, f"two devices hold the same expert slice: {los}"
        _check_uniform_devices(mesh)
    assert idx_l1.dtype == ttnn.uint16 and scores_l1.dtype == ttnn.bfloat16, (idx_l1.dtype, scores_l1.dtype)
    cores = []
    for name, t in (("idx", idx_l1), ("scores", scores_l1)):
        mc = t.memory_config()
        assert (
            mc.buffer_type == ttnn.BufferType.L1 and t.layout == ttnn.ROW_MAJOR_LAYOUT
        ), f"{name}: not an L1 row-major shard"
        assert tuple(t.shape)[-1] == 8, f"{name}: the last dim is the router's top-8, got {tuple(t.shape)}"
        grid = mc.shard_spec.grid.ranges()
        assert len(grid) == 1 and grid[0].start == grid[0].end, f"{name}: the shard must sit on ONE core"
        assert tuple(mc.shard_spec.shape)[1] == 8, f"{name}: shard row = 8 picks (16 B), got {mc.shard_spec.shape}"
        cores.append((grid[0].start.x, grid[0].start.y))
    assert cores[0] == cores[1], f"idx and scores shards on different cores {cores}"
    c = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*cores[0]))
    return Route(idx_l1, scores_l1, local_lo, int(c.x), int(c.y))


def identity_tile(mesh):
    """The 32 x 32 identity as one bfp4 tile (exact: 0 / 1), replicated in DRAM (gpt_oss ``bfp4_identity``)."""
    return ttnn.from_torch(
        torch.eye(TILE)[None, None],
        dtype=ttnn.bfloat4_b,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _rm_tensor(mesh, pages: int, rows: int):
    return ttnn.from_torch(
        torch.zeros(pages, rows * TILE),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def act_tensor(mesh, inter: int, rows: int):
    tile, nblk = _geom(rows)
    return _rm_tensor(mesh, MAX_ACTIVE * nblk * (inter // TILE), tile)


def act_to_rows(pages: torch.Tensor, slot: int, it: int, rows: int) -> torch.Tensor:
    """[MAX_ACTIVE * NBLK * it, ROWS * 32] act pages -> the [rows, I] activations of expert slot ``slot`` (block m = rows 8m ..)."""
    tile, nblk = _geom(rows)
    return torch.cat(
        [short_pages_to_rows(pages[(slot * nblk + m) * it : (slot * nblk + m + 1) * it], tile) for m in range(nblk)]
    )


def out_tensor(mesh, hidden: int, rows: int):
    return _rm_tensor(mesh, hidden // TILE, rows)


def block_out_tensor(mesh, hidden: int):
    """The down program's output with a shared partial: bf16 TILE [1, 1, 32, H], DRAM interleaved (the RoutedTail.out contract)."""
    return ttnn.from_torch(
        torch.zeros(1, 1, TILE, hidden),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def short_pages_to_rows(pages: torch.Tensor, rows: int) -> torch.Tensor:
    """[P, rows * 32] short-tile pages -> [rows, P * 32]: element (r, 32 c + j) is page c, face 0 / 1 (j < 16 / >= 16), face row r."""
    P = pages.shape[0]
    p = pages.reshape(P, 2, rows, 16)  # face, row, column-in-face
    return p.permute(2, 0, 1, 3).reshape(rows, P * TILE)


def _need(t, name, dtype, layout, shape):
    """Audit 2 E3: the dtype / layout / trailing shape the kernels' page arithmetic assumes (silent garbage otherwise)."""
    assert t.dtype == dtype, f"{name}: dtype {t.dtype} != {dtype}"
    assert t.layout == layout, f"{name}: layout {t.layout} != {layout}"
    got = tuple(t.shape)
    assert got[-len(shape) :] == tuple(shape) and all(
        d == 1 for d in got[: -len(shape)]
    ), f"{name}: shape {got} != {tuple(shape)}"


def _check_rows(rows: int, fidelity):
    assert rows in ROWS_OK, f"custom_mm in0 tile height must be one of {ROWS_OK}, got {rows}"
    assert fidelity == ttnn.MathFidelity.LoFi, "custom_mm is LoFi only"


def _group_of(rows: int) -> int:
    """K-M: 32 rows run as row groups of RG_GROUP cores (one 8-row block each); every other rows value is the K2a program."""
    return RG_GROUP if rows == RG_ROWS else 1


def _rg_semaphores(op):
    """rg_mc.h: ids 0..2 = credits of receiver 1..3 (on the sender), id 3 = the chunk counter word (on the receivers), both start at 0 on every launch."""
    return [
        ttnn.SemaphoreDescriptor(id=i, core_ranges=op.cores, initial_value=0) for i in range(4)
    ]  # rg_mc.h: ready[0..2] (one credit counter per receiver, on the sender), valid[3]


class GateUpStreamCmm(_BankStreamOp):
    """(x, ids, scores, weights, ident, act): act[j] = score_j[:, None] * silu(x @ Wg_e) * (x @ Wu_e) for the active experts e = ids[1 + j],
    j < A, on the first ``rows`` rows of x, as short tiles (see the module doc)."""

    def __init__(
        self,
        mesh,
        hidden: int,
        inter: int,
        experts: int,
        rows: int = 8,
        readers: int = 2,
        score_depth: int = 4,
        fidelity=ttnn.MathFidelity.LoFi,
        trim: float = 1.0,
    ):
        super().__init__(mesh, readers, group=_group_of(rows))
        _check_rows(rows, fidelity)
        # the tail's trim_constant; the device-side routing (route=...) applies it, a host-built scores tensor must already carry it
        self.trim_k = int(round((trim - 1.0) * (1 << 20)))
        assert (
            self.trim_k >= 0
        ), f"trim {trim} < 1: K = {self.trim_k} < 0 (audit-2 G4: the tail's formula differs for K < 0)"
        self.last_route = (
            None  # the Route of the last call: DownStreamCmm(gu=...) checks its own against it (audit-2 G7)
        )
        self.rows, self.hidden, self.experts = rows, hidden, experts
        self.tile, self.nblk = _geom(rows)
        self.kt, self.it = hidden // TILE, inter // TILE
        assert hidden % TILE == 0 and inter % TILE == 0
        assert self.kt <= 255, "custom_mm: kt above 255 needs the in0 page to be exactly the two faces"
        self.P = self.it // self.banks
        assert self.P % readers == 0, f"{self.P} column pairs per bank do not split over {readers} readers"
        self.pairs = self.P // readers
        # audit 2 E3: act page j * it + col0 + p is written by exactly one (core, pair): every one of the `it` pages per expert slot
        assert self.pairs * (len(self.assignments) // self.group) == self.it, (
            f"gate|up geometry: pairs {self.pairs} x column owners {len(self.assignments) // self.group} != intermediate tiles {self.it} "
            "(some act pages would stay unwritten)"
        )
        self.col_bytes = self.kt * BFP4_TILE_BYTES
        self.expert_stride = 2 * self.P * self.col_bytes
        self.page_bytes = _page_bytes(self.kt, BFP4_TILE_BYTES)
        self.score_depth = score_depth

    def weight_rows(self, experts: int) -> int:
        return experts * 2 * self.P * self.kt * TILE

    def check_tensors(self, x, ids, scores, weights, ident, act, route=None):
        R = self.rows
        _need(x, "x", ttnn.bfloat16, ttnn.TILE_LAYOUT, (TILE, self.hidden))
        _need(ids, "ids", ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, (IDS_PAGE_BYTES // 2,))
        _need(scores, "scores", ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (self.experts, TILE))
        _need(ident, "identity", ttnn.bfloat4_b, ttnn.TILE_LAYOUT, (TILE, TILE))
        _need(act, "act", ACT_DTYPE, ttnn.ROW_MAJOR_LAYOUT, (MAX_ACTIVE * self.nblk * self.it, self.tile * TILE))
        assert weights.dtype == ttnn.bfloat4_b, f"weights: dtype {weights.dtype} != bfloat4_b"

    def __call__(
        self, x, ids, scores, weights, ident, act, route: Route | None = None, scores_pretrimmed: bool = False
    ):
        self.check_tensors(x, ids, scores, weights, ident, act)
        _check_trim_route(self.trim_k, route, scores_pretrimmed)
        if route:
            _check_route(route, self.rows, self.experts)
        self.last_route = route
        io = [weights, x, ids, scores, ident, *(route.tensors if route else []), act]
        return _launch(io, lambda r: self._program(x, ids, scores, weights, ident, act, r), route)

    def _program(self, x, ids, scores, weights, ident, act, route):
        R, NB = self.tile, self.nblk  # R = the short tile height, NB row blocks (live rows = R * NB)
        rg = self.group if self.group > 1 else 0
        if rg:
            NB = 1  # a row-group core computes ONE block; the layouts (route, act pages) are those of all `rg` blocks
        tiny = R * 64
        bufs = (
            3 if NB == 1 else 4
        )  # NB > 1: the (gate, up) pair (2 blocks) stays resident: the ring holds a multiple of 2 blocks
        ids_page = ROUTE_PAGE_BYTES if route else IDS_PAGE_BYTES
        cb_x, cb_w, cb_idx, cb_meta, cb_ids, cb_scr, cb_sc, cb_id, cb_act = 0, 1, 2, 3, 4, 5, 6, 7, 16
        short = [R, TILE]
        # audit 2 E5: init_short(cb_sc, cb_id) re-uses the unpack configuration of init_short(cb_x, cb_w) (no reconfig), so the swapped pair MUST have the
        # same data format and page size: one definition each (dtype, page bytes), used for both CBs of a pair
        x_fmt = (ttnn.bfloat16, tiny)  # cb_x and cb_sc (short bf16 tiles)
        w_fmt = (ttnn.bfloat4_b, BFP4_TILE_BYTES)  # cb_w and cb_id (bfp4 32 x 32 tiles)
        cbs = [
            self._cb(cb_x, *x_fmt, NB * self.kt, tile=short),
            self._cb(cb_w, *w_fmt, bufs * self.kt),
            self._cb(cb_idx, ttnn.uint16, ids_page, 1),
            self._cb(cb_meta, ttnn.bfloat16, 64, 1, tile=[1, TILE]),
            self._cb(cb_ids, ttnn.uint16, ids_page, 1),
            self._cb(cb_scr, ttnn.bfloat16, 64 * MAX_ACTIVE, 1),
            self._cb(cb_sc, *x_fmt, self.score_depth * NB, tile=short),
            self._cb(cb_id, *w_fmt, 1),
            self._cb(cb_act, ACT_DTYPE, tiny, 2, tile=short),
        ]
        for i, cb in (
            (cb_x, cbs[0]),
            (cb_sc, cbs[6]),
            (cb_act, cbs[8]),
        ):  # E4: the short-tile descriptors cannot be dropped by a refactor
            f = cb.format_descriptors[0]
            assert (
                f.page_size == tiny and f.tile.height == R
            ), f"cb {i}: page {f.page_size} tile height {f.tile.height} != {tiny} / {R}"
        reader_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for core, bank, r, vc in self.assignments:
            idx_a = route.idx.buffer_address() if route else ids.buffer_address()
            sc_a = route.scores.buffer_address() if route else scores.buffer_address()
            rd_x, wr_x = [], []  # XS_ROUTE_DEV extra runtime args (xs_route.h)
            if route:
                rd_x, wr_x = [route.drain_x, route.drain_y, route.local_lo, sc_a], [
                    route.drain_x,
                    route.drain_y,
                    route.local_lo,
                ]
            reader_rt[core.x][core.y] = (
                [
                    weights.buffer_address(),
                    idx_a,
                    bank,
                    vc,
                    r * 2 * self.pairs * self.col_bytes,
                ]
                + rd_x
                + self.rg_args.get((core.x, core.y), [])
            )
            writer_rt[core.x][core.y] = (
                [
                    x.buffer_address(),
                    act.buffer_address(),
                    idx_a,
                    sc_a,
                    ident.buffer_address(),
                    bank * self.P + r * self.pairs,
                ]
                + wr_x
                + ([self.blk[(core.x, core.y)]] if rg else [])
            )
        reader_ct = [
            cb_w,
            cb_idx,
            cb_meta,
            self.kt,
            2 * self.pairs,
            self.expert_stride,
            BFP4_TILE_BYTES,
            self.page_bytes,
            IDS_PAGE_BYTES,
        ]
        reader_ct += ttnn.TensorAccessorArgs(ids).get_compile_time_args()
        writer_ct = [cb_x, cb_act, cb_sc, cb_ids, cb_scr, cb_id, self.kt, self.pairs, self.it, self.score_depth]
        writer_ct += [IDS_PAGE_BYTES, 64, BFP4_TILE_BYTES]
        for t in (x, act, ids, scores, ident):
            writer_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        compute_ct = [cb_x, cb_w, cb_meta, cb_sc, cb_id, cb_act, self.kt, self.pairs]
        dm = ttnn.DataMovementConfigDescriptor
        defs = _defines(R, self.experts, route, self.trim_k, nblk=NB, bufs=bufs if NB > 1 else 0, rg=rg)
        _check_xg_rings(defs, NB, self.kt, cbs[1].total_size // BFP4_TILE_BYTES, cbs[6].total_size // tiny)
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "xg_reader.cpp"),
                core_ranges=self.cores,
                compile_time_args=reader_ct,
                runtime_args=reader_rt,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
                defines=defs,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "xg_cmm_writer.cpp"),
                core_ranges=self.cores,
                compile_time_args=writer_ct,
                runtime_args=writer_rt,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
                defines=defs,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "xg_cmm_compute.cpp"),
                core_ranges=self.cores,
                compile_time_args=compute_ct,
                runtime_args=[],
                defines=defs,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
                ),
            ),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=_rg_semaphores(self) if rg else [], cbs=cbs)


class DownStreamCmm(_BankStreamOp):
    """(act, ids, weights, out): out[:, c] = sum_j act_j . Wd_{ids[1 + j]}[:, c] for the active experts, on short tiles (see the module doc).
    The routing weights are already in act (gate|up scales every row), so the sum over the experts IS the routed output of the live rows.
    """

    def __init__(
        self,
        mesh,
        hidden: int,
        inter: int,
        experts: int,
        rows: int = 8,
        readers: int = 2,
        num_buffers: int = 4,
        fidelity=ttnn.MathFidelity.LoFi,
        gu: "GateUpStreamCmm | None" = None,
    ):
        super().__init__(mesh, readers, group=_group_of(rows))
        _check_rows(rows, fidelity)
        self.gu = gu  # audit-2 G7: the xg op this xd consumes the act of: both programs decode the SAME Route (checked per call)
        self.rows, self.experts = rows, experts
        self.tile, self.nblk = _geom(rows)
        assert hidden % TILE == 0 and inter % TILE == 0
        self.kt = inter // TILE  # K tiles of a column = act tiles of an expert
        self.ht = hidden // TILE
        assert self.ht % (self.banks * readers) == 0
        self.cols = self.ht // self.banks // readers
        # audit 2 E3: out page col0 + c is written by exactly one core
        assert (
            self.cols * (len(self.assignments) // self.group) == self.ht
        ), f"down geometry: cols {self.cols} x column owners {len(self.assignments) // self.group} != output tiles {self.ht} (some out pages would stay unwritten)"
        assert (
            self.nblk // self.group * self.cols <= 8 if self.group > 1 else self.nblk * self.cols <= 8
        ), "the output tiles of a core stay in DEST (4 FP32 tiles, 8 with SyncFull: nblk * cols tiles)"
        self.col_bytes = self.kt * BFP4_TILE_BYTES
        self.expert_stride = (self.ht // self.banks) * self.col_bytes
        self.num_buffers = num_buffers

    def weight_rows(self, experts: int) -> int:
        return experts * self.ht * self.kt * TILE

    def check_tensors(self, act, ids, weights, out, shared=None):
        R = self.tile
        _need(act, "act", ACT_DTYPE, ttnn.ROW_MAJOR_LAYOUT, (MAX_ACTIVE * self.nblk * self.kt, R * TILE))
        _need(ids, "ids", ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, (IDS_PAGE_BYTES // 2,))
        assert shared is not None or self.nblk == 1, "rows > 8 write the full [1,1,32,H] tile: shared= is required"
        if shared is None:
            _need(out, "out", ACT_DTYPE, ttnn.ROW_MAJOR_LAYOUT, (self.ht, R * TILE))
        else:  # the block partial: the shared partial's shape, whole tiles
            for n, t in (("out", out), ("shared", shared)):
                _need(t, n, ACT_DTYPE, ttnn.TILE_LAYOUT, (TILE, self.ht * TILE))
                assert t.memory_config().buffer_type == ttnn.BufferType.DRAM, f"{n}: not DRAM interleaved"
            assert shared.buffer_address() != out.buffer_address(), "shared and out must be different buffers"
        assert weights.dtype == ttnn.bfloat4_b, f"weights: dtype {weights.dtype} != bfloat4_b"

    def check_route_pairing(self, route):
        """audit-2 G7: both programs of a layer decode the SAME Route object (a different local_lo / drain / shard decodes a different active set in xd)."""
        assert (
            self.gu is None or route is self.gu.last_route
        ), "G7: xd's route is not the object the paired xg ran with (the two programs must decode the same routing)"

    def __call__(self, act, ids, weights, out, route: Route | None = None, shared=None):
        """``shared`` (K2a-2): the shared partial [1,1,32,H] bf16 TILE; ``out`` is then the block partial [1,1,32,H] TILE: rows < rows =
        routed + shared (added in DEST), every other row = the shared row (the tail's contract), every page written in full each call.
        """
        self.check_tensors(act, ids, weights, out, shared)
        self.check_route_pairing(route)
        if route:
            _check_route(route, self.rows, self.experts)
        io = [weights, act, ids, *(route.tensors if route else []), *([shared] if shared is not None else []), out]
        return _launch(io, lambda r: self._program(act, ids, weights, out, r, shared), route)

    def _program(self, act, ids, weights, out, route, shared):
        R, NB = self.tile, self.nblk
        rg = self.group if self.group > 1 else 0
        if rg:
            NB = 1  # a row-group core computes ONE block of the rg blocks of the act / out layouts
        tiny = R * 64
        ids_page = ROUTE_PAGE_BYTES if route else IDS_PAGE_BYTES
        cb_act, cb_w, cb_idx, cb_meta, cb_ids, cb_sh, cb_stage, cb_out = 0, 1, 2, 3, 4, 5, 6, 16
        short = [R, TILE]
        cbs = [
            self._cb(cb_act, ACT_DTYPE, tiny, 2 * NB * self.kt, tile=short),
            self._cb(cb_w, ttnn.bfloat4_b, BFP4_TILE_BYTES, self.num_buffers * self.kt),
            self._cb(cb_idx, ttnn.uint16, ids_page, 1),
            self._cb(cb_meta, ttnn.bfloat16, 64, 1, tile=[1, TILE]),
            self._cb(cb_ids, ttnn.uint16, ids_page, 1),
            self._cb(cb_out, ACT_DTYPE, tiny, NB * self.cols, tile=short),
        ]
        if shared is not None:
            cbs += [
                self._cb(cb_sh, ACT_DTYPE, tiny, NB * self.cols, tile=short),
                self._cb(cb_stage, ttnn.bfloat16, 2048, self.cols),
            ]
            _check_dest_reuse_cbs(cbs[0], cbs[6])
        for i, cb in ((cb_act, cbs[0]), (cb_out, cbs[5])):
            f = cb.format_descriptors[0]
            assert (
                f.page_size == tiny and f.tile.height == R
            ), f"cb {i}: page {f.page_size} tile height {f.tile.height} != {tiny} / {R}"
        reader_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for core, bank, r, vc in self.assignments:
            idx_a = route.idx.buffer_address() if route else ids.buffer_address()
            x_args = []  # XS_ROUTE_DEV extra runtime args (xs_route.h)
            if route:
                x_args = [route.drain_x, route.drain_y, route.local_lo, route.scores.buffer_address()]
            reader_rt[core.x][core.y] = (
                [
                    weights.buffer_address(),
                    idx_a,
                    bank,
                    vc,
                    r * self.cols * self.col_bytes,
                ]
                + x_args
                + self.rg_args.get((core.x, core.y), [])
            )
            writer_rt[core.x][core.y] = (
                [
                    act.buffer_address(),
                    out.buffer_address(),
                    idx_a,
                    (self.ht // self.banks) * bank + r * self.cols,
                ]
                + x_args
                + ([shared.buffer_address()] if shared is not None else [])
                + ([self.blk[(core.x, core.y)]] if rg else [])
            )
        reader_ct = [
            cb_w,
            cb_idx,
            cb_meta,
            self.kt,
            self.cols,
            self.expert_stride,
            BFP4_TILE_BYTES,
            IDS_PAGE_BYTES,
            self.num_buffers,
            1,
        ]
        reader_ct += ttnn.TensorAccessorArgs(ids).get_compile_time_args()
        writer_ct = [cb_act, cb_out, cb_ids, self.kt, self.cols, IDS_PAGE_BYTES]
        for t in (act, out, ids):
            writer_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        compute_ct = [cb_act, cb_w, cb_meta, cb_out, self.kt, self.cols]
        if shared is not None:
            writer_ct += [cb_sh, cb_stage] + ttnn.TensorAccessorArgs(shared).get_compile_time_args()
            compute_ct += [cb_sh]
        dm = ttnn.DataMovementConfigDescriptor
        defs = _defines(R, self.experts, route, shared=shared is not None, nblk=NB, rg=rg)
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "xd_reader.cpp"),
                core_ranges=self.cores,
                compile_time_args=reader_ct,
                runtime_args=reader_rt,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
                defines=defs,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "xd_cmm_writer.cpp"),
                core_ranges=self.cores,
                compile_time_args=writer_ct,
                runtime_args=writer_rt,
                config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
                defines=defs,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "xd_cmm_compute.cpp"),
                core_ranges=self.cores,
                compile_time_args=compute_ct,
                runtime_args=[],
                defines=defs,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.LoFi,
                    fp32_dest_acc_en=True,
                    math_approx_mode=False,
                    dst_full_sync_en=NB * self.cols
                    > 4,  # 8 FP32 DEST tiles when both row blocks' output columns stay in DEST
                ),
            ),
        ]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=_rg_semaphores(self) if rg else [], cbs=cbs)
