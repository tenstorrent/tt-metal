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

ROWS_OK = (
    2,
    4,
    8,
)  # rows = 1: the x gather's second face piece (32 B) is not 64 B aligned to its L1 slot (sim UndefinedBehavior in noc_cmd_ctrl: read alignment)


ROUTE_PAGE_BYTES = (
    1536  # xs_route.h kPageBytes: the ids page + the raw idx / score rows + the rank table of the device-side decode
)


def _defines(rows: int, experts: int, route: "Route | None" = None):
    """ROWS, the active-count clamp and the expert-id clamp (audit 2 E4: an id >= XS_E_LOCAL reads expert 0 with a zero scale);
    XS_ROUTE_DEV with a ``route`` (the ids / scale rows are decoded on device from moe_front's idx / scores shards)."""
    d = [("ROWS", str(rows)), ("XS_MAX_ACTIVE", str(MAX_ACTIVE)), ("XS_E_LOCAL", str(experts))]
    return d + [("XS_ROUTE_DEV", "1")] if route else d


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


def make_route(mesh, idx_l1, scores_l1, local_lo: int) -> Route:
    """Check the two shards (dtype, layout, one common core, 16 B rows) and take the drain core's NoC coordinates from the host API."""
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
    return _rm_tensor(mesh, MAX_ACTIVE * (inter // TILE), rows)


def out_tensor(mesh, hidden: int, rows: int):
    return _rm_tensor(mesh, hidden // TILE, rows)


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
    ):
        super().__init__(mesh, readers)
        _check_rows(rows, fidelity)
        self.rows, self.hidden, self.experts = rows, hidden, experts
        self.kt, self.it = hidden // TILE, inter // TILE
        assert hidden % TILE == 0 and inter % TILE == 0
        assert self.kt <= 255, "custom_mm: kt above 255 needs the in0 page to be exactly the two faces"
        self.P = self.it // self.banks
        assert self.P % readers == 0, f"{self.P} column pairs per bank do not split over {readers} readers"
        self.pairs = self.P // readers
        # audit 2 E3: act page j * it + col0 + p is written by exactly one (core, pair): every one of the `it` pages per expert slot
        assert self.pairs * len(self.assignments) == self.it, (
            f"gate|up geometry: pairs {self.pairs} x cores {len(self.assignments)} != intermediate tiles {self.it} "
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
        _need(act, "act", ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (MAX_ACTIVE * self.it, R * TILE))
        assert weights.dtype == ttnn.bfloat4_b, f"weights: dtype {weights.dtype} != bfloat4_b"

    def __call__(self, x, ids, scores, weights, ident, act, route: Route | None = None):
        self.check_tensors(x, ids, scores, weights, ident, act)
        R, tiny = self.rows, self.rows * 64
        ids_page = ROUTE_PAGE_BYTES if route else IDS_PAGE_BYTES
        cb_x, cb_w, cb_idx, cb_meta, cb_ids, cb_scr, cb_sc, cb_id, cb_act = 0, 1, 2, 3, 4, 5, 6, 7, 16
        short = [R, TILE]
        # audit 2 E5: init_short(cb_sc, cb_id) re-uses the unpack configuration of init_short(cb_x, cb_w) (no reconfig), so the swapped pair MUST have the
        # same data format and page size: one definition each (dtype, page bytes), used for both CBs of a pair
        x_fmt = (ttnn.bfloat16, tiny)  # cb_x and cb_sc (short bf16 tiles)
        w_fmt = (ttnn.bfloat4_b, BFP4_TILE_BYTES)  # cb_w and cb_id (bfp4 32 x 32 tiles)
        cbs = [
            self._cb(cb_x, *x_fmt, self.kt, tile=short),
            self._cb(cb_w, *w_fmt, 3 * self.kt),
            self._cb(cb_idx, ttnn.uint16, ids_page, 1),
            self._cb(cb_meta, ttnn.bfloat16, 64, 1, tile=[1, TILE]),
            self._cb(cb_ids, ttnn.uint16, ids_page, 1),
            self._cb(cb_scr, ttnn.bfloat16, 64 * MAX_ACTIVE, 1),
            self._cb(cb_sc, *x_fmt, self.score_depth, tile=short),
            self._cb(cb_id, *w_fmt, 1),
            self._cb(cb_act, ttnn.bfloat16, tiny, 2, tile=short),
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
            reader_rt[core.x][core.y] = [
                weights.buffer_address(),
                idx_a,
                bank,
                vc,
                r * 2 * self.pairs * self.col_bytes,
            ] + rd_x
            writer_rt[core.x][core.y] = [
                x.buffer_address(),
                act.buffer_address(),
                idx_a,
                sc_a,
                ident.buffer_address(),
                bank * self.P + r * self.pairs,
            ] + wr_x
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
        defs = _defines(R, self.experts, route)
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
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        return ttnn.generic_op([weights, x, ids, scores, ident, *(route.tensors if route else []), act], program)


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
    ):
        super().__init__(mesh, readers)
        _check_rows(rows, fidelity)
        self.rows, self.experts = rows, experts
        assert hidden % TILE == 0 and inter % TILE == 0
        self.kt = inter // TILE  # K tiles of a column = act tiles of an expert
        self.ht = hidden // TILE
        assert self.ht % (self.banks * readers) == 0
        self.cols = self.ht // self.banks // readers
        # audit 2 E3: out page col0 + c is written by exactly one core
        assert (
            self.cols * len(self.assignments) == self.ht
        ), f"down geometry: cols {self.cols} x cores {len(self.assignments)} != output tiles {self.ht} (some out pages would stay unwritten)"
        assert self.cols <= 4, "the output tiles of a core stay in DEST (4 FP32 tiles)"
        self.col_bytes = self.kt * BFP4_TILE_BYTES
        self.expert_stride = (self.ht // self.banks) * self.col_bytes
        self.num_buffers = num_buffers

    def weight_rows(self, experts: int) -> int:
        return experts * self.ht * self.kt * TILE

    def check_tensors(self, act, ids, weights, out):
        R = self.rows
        _need(act, "act", ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (MAX_ACTIVE * self.kt, R * TILE))
        _need(ids, "ids", ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, (IDS_PAGE_BYTES // 2,))
        _need(out, "out", ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, (self.ht, R * TILE))
        assert weights.dtype == ttnn.bfloat4_b, f"weights: dtype {weights.dtype} != bfloat4_b"

    def __call__(self, act, ids, weights, out, route: Route | None = None):
        self.check_tensors(act, ids, weights, out)
        R, tiny = self.rows, self.rows * 64
        ids_page = ROUTE_PAGE_BYTES if route else IDS_PAGE_BYTES
        cb_act, cb_w, cb_idx, cb_meta, cb_ids, cb_out = 0, 1, 2, 3, 4, 16
        short = [R, TILE]
        cbs = [
            self._cb(cb_act, ttnn.bfloat16, tiny, 2 * self.kt, tile=short),
            self._cb(cb_w, ttnn.bfloat4_b, BFP4_TILE_BYTES, self.num_buffers * self.kt),
            self._cb(cb_idx, ttnn.uint16, ids_page, 1),
            self._cb(cb_meta, ttnn.bfloat16, 64, 1, tile=[1, TILE]),
            self._cb(cb_ids, ttnn.uint16, ids_page, 1),
            self._cb(cb_out, ttnn.bfloat16, tiny, self.cols, tile=short),
        ]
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
            reader_rt[core.x][core.y] = [
                weights.buffer_address(),
                idx_a,
                bank,
                vc,
                r * self.cols * self.col_bytes,
            ] + x_args
            writer_rt[core.x][core.y] = [
                act.buffer_address(),
                out.buffer_address(),
                idx_a,
                (self.ht // self.banks) * bank + r * self.cols,
            ] + x_args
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
        dm = ttnn.DataMovementConfigDescriptor
        defs = _defines(R, self.experts, route)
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
                    math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, math_approx_mode=False
                ),
            ),
        ]
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        return ttnn.generic_op([weights, act, ids, *(route.tensors if route else []), out], program)
