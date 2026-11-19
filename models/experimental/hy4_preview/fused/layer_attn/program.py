# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The attention half of a Hy4-preview decoder layer for 8 token rows on the 8x4 mesh (PLAN.md has the plan, the
cores, the L1 arena and the wait graph; this builds it). Two programs under one trace:

    P1   root chip, 16 site cores   iHC pass (fused/ihc_site): post of the sublayer before (optional) + pre, the
                                    input RMSNorm on the same cores, x [8, 6144] BF16 (normalised) to the sender
         X1                         the root's sender -> every chip's pre hub (fused/layer_common/transport.py)
         every chip, pre group      fused/projections pre units: q_a's 2 tiles and their lane sums, the pool tile,
                                    the gate of the chip's 2 heads (kept on the chip for P2)
         Xa                         q_a tiles -> every chip's query hub x buffer; statistic tile -> its lane landing
         every chip, query group    the chips' lane sums added (Float32), then fused/projections query units: the
                                    absorbed queries of the chip's 2 heads, [2, 8 users, 576] BF16
         X3                         -> the landing core of the chip's head group on every chip
    P2   (attention, X4, post, X5: not built yet)

State (2026-11-19): P1 is mock-compiled; nothing has run on the board.

Pieces, used through their interfaces:
  fused/projections  one ProjProgram per group for the whole mesh (cores=, hub=, rect=, hub_buffers=, weights=): its
                     units and hub in one rectangle of cores, its hub buffers ranges of this piece's arena, its
                     weight stream one mesh tensor with a shard per chip, the gate units their own done group. Its
                     hub kernel is replaced by a wrapper that includes proj_hub.cpp. Every chip gets a pool unit
                     (zero weights where the chip has no pool column), so the 32 programs differ in runtime
                     arguments only.
  fused/ihc_site     IhcSite.program(norm_out=...) on the root, as fused/layer_mlp has it.
  fused/collective   its sender kernel through layer_common.sender (explicit ops).

Precision: the iHC pass and the norm are fp32 (SFPU); x travels as BF16; the projections' matmuls are what
``fidelity`` says ("custom_mm": LoFi, the board-proven default of fused/projections; "recommended": hifi_mm at the
schedule that takes the operands whole) on BFP8 weights (layout.stored); the lane sums are Float32.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import ttnn
from models.experimental.hy4_preview.fused.collective import collective as cl
from models.experimental.hy4_preview.fused.ihc_site import layout as ihc_layout
from models.experimental.hy4_preview.fused.ihc_site.op import IhcSite, NormOut, SiteRef
from models.experimental.hy4_preview.fused.layer_common import transport as tp
from models.experimental.hy4_preview.fused.layer_common.sender import Sender, mesh_branches, unicast
from models.experimental.hy4_preview.fused.projections import layout as L
from models.experimental.hy4_preview.fused.projections import prepare as PP
from models.experimental.hy4_preview.fused.projections import program as P
from models.experimental.hy4_preview.reference.ihc import IHCConfig

KERNEL_DIR = Path(__file__).parent / "kernels"
HIDDEN = L.HIDDEN
ROW_TILE = P.ROW_TILE  # bytes of an [8, 32] BF16 tile
PAYLOAD = 2 * L.ROWS * HIDDEN  # x [8, 6144] BF16
CHIPS = L.CHIPS

# ---- cores (PLAN.md section 3) -------------------------------------------------------------------------------------
SENDER = (6, 8)
REDUCE = [(6, 4), (6, 5), (6, 6), (6, 7)]
PRE_RECT, PRE_HUB = ((0, 0), (3, 3)), (3, 3)
QUERY_RECT, QUERY_HUB = ((7, 0), (10, 3)), (10, 3)
MERGE = [(5, y) for y in range(8)]  # merge core of user y; landing core of query group y (P2 reads it)
SITE = dict(num_cores=16, origin=(5, 0), per_row=2, cb_base=32)

# ---- the arena: one L1 tensor over the grid, each core uses its copy for its role (PLAN.md section 4) --------------
ARENA_BYTES = 307_200
# sender core
A_STAGING = 0  # the transport's staging (X1 on the root in P1, X5 in P2)
A_XA = 98_304  # q_a 2 tiles | pool tile | - | the statistic tile at + 2048, the first quarter of a zero Float32 page
A_X3 = 106_496  # the absorbed queries, 36 tiles
A_PARSE = 131_072  # the sender's parse page (parse_only builds)
# reduce cores
A_LANDING1, A_LANDING2 = 0, 98_304
# pre hub
A_PRE_X, A_PRE_OUT, A_PRE_STAT, A_PRE_META, A_PRE_STATUS = 0, 99_328, 111_104, 112_128, 113_664
# query hub
A_Q_X, A_Q_OUT, A_Q_META, A_Q_STATUS, A_Q_LANES = 0, 33_792, 52_224, 53_760, 55_168
# merge cores
A_M_QUERY = 0  # 4 chips x 36 tiles: the absorbed queries of the head group, [chip][head][tile]
STAT_PAGE = 4096  # a chip's statistic tile travels as the first quarter of a Float32 [32, 32] page
QUERY_OUT = L.HEADS_PER_CHIP * P.LAT_TILES * ROW_TILE  # 18,432

# ---- this piece's words (kernels/attn_common.hpp) -------------------------------------------------------------------
W_QA, W_LANES, W_POOL, W_QARR, W_COLARR, W_ROWARR, W_QGO, W_COLMASK, W_ROWMASK, W_LOCAL, W_CTX, W_SERVED = range(12)
W_ASTATUS, W_ARUNS, W_CGROUP, W_CROW = 18, 19, 20, 28
A_WORDS = 32
REST_WORDS = list(range(12)) + list(range(12, 19)) + list(range(20, 29))  # zero after a run that completed
CB_LAND, CB_SUM = 24, 25  # on the query hub core


def is_mock() -> bool:
    return tp.is_mock()


def rect_cores(rect):
    (x0, y0), (x1, y1) = rect
    return [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]


def rect_set(rect):
    (x0, y0), (x1, y1) = rect
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def bf16_bytes(values: torch.Tensor) -> np.ndarray:
    """BF16 values (any shape, row-major) -> their bytes."""
    return values.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()


def bytes_bf16(raw, shape=None) -> torch.Tensor:
    t = torch.from_numpy(np.frombuffer(bytes(raw), dtype=np.int16).copy()).view(torch.bfloat16).float()
    return t if shape is None else t.reshape(shape)


def bytes_f32(raw) -> torch.Tensor:
    return torch.from_numpy(np.frombuffer(bytes(raw), dtype=np.float32).copy())


class AttnLayer:
    """The programs and their persistent state. ``chips``: the chips that take part (default all 32; fewer only
    for bring-up: what the absent chips would have sent is then written into the landings by the host)."""

    def __init__(
        self,
        mesh_device,
        root=(0, 0),
        chips=None,
        full=False,
        timing=False,
        wait_limit=30_000_000,
        fmt="bfp8",
        fidelity="custom_mm",
        proj_defines=(),
        parse_only=False,
    ):
        """parse_only: every chip's sender is built parse-only (layer_common Sender(parse_page=...)): it writes its
        argument table as it read it to arena offset A_PARSE on the sender core and sends nothing; ``parsed`` then
        holds what each chip's page must be. The other kernels run into their bounded waits."""
        self.parse_only, self.parsed = parse_only, {}
        assert not full, "the full-indexer layer is not built yet"
        self.mesh = mesh_device
        self.topo = tp.Topology(tuple(mesh_device.shape), root, chips)
        self.full, self.timing, self.wait_limit, self.fmt = full, timing, int(wait_limit), fmt
        grid = mesh_device.compute_with_storage_grid_size()
        self.grid = (grid.x, grid.y)
        self.arena = tp.core_buffer(mesh_device, tp.grid_set(mesh_device), ARENA_BYTES, ttnn.uint32, width=256)
        self.words = tp.core_buffer(mesh_device, tp.grid_set(mesh_device), 4 * A_WORDS, ttnn.uint32, width=A_WORDS)
        self.rope = tp.core_buffer(mesh_device, [QUERY_HUB], 2 * ROW_TILE)  # cos | sin tiles of the rows' positions
        ttnn.synchronize_device(mesh_device)
        self.arena_address = tp.address(self.arena)
        self.words_address = tp.address(self.words)
        self.t = tp.Transport(
            mesh_device,
            self.topo,
            PRE_HUB,
            SENDER,
            REDUCE,
            PAYLOAD,
            wait_limit=wait_limit,
            timing=timing,
            arena=(self.arena, {"staging": A_STAGING, "landing1": A_LANDING1, "landing2": A_LANDING2}),
            x_address=self.at(A_PRE_X),
        )
        self.defines = self.t.defines + [("HY4A_WORDS", f"{self.words_address}u")]
        self.include_paths = [str(KERNEL_DIR), str(tp.KERNEL_DIR), str(cl.KERNEL_DIR), str(P.KERNEL_DIR)]

        self.cfg = IHCConfig(dim=HIDDEN)
        self.site = IhcSite(mesh_device, self.cfg, f_dtype=ttnn.bfloat16, **SITE)
        self.xn = self.site.empty_rows(ttnn.bfloat16)
        self.y = self.site.empty_rows(ttnn.float32)
        self.f = self.site.empty_rows(ttnn.bfloat16)
        self.streams = self.site.streams_to_device(torch.zeros(L.ROWS, 4, HIDDEN))
        self.gamma = self.table = None
        self.site_index = 0

        self.proj_kw = dict(fmt=fmt, defines=list(proj_defines) + ([("HY4_TIMING", "1")] if timing else []))
        if fidelity != "custom_mm":
            self.proj_kw["fidelity"] = fidelity
        self.pre = self.query = None
        self._check_cores()
        self._programs = {}
        self._shadow = None
        ttnn.synchronize_device(mesh_device)

    # ------------------------------------------------------------------------------------------ construction
    def at(self, offset) -> int:
        """The L1 address of arena offset ``offset`` (on whichever core uses it)."""
        assert 0 <= offset < ARENA_BYTES and offset % 64 == 0, offset
        return self.arena_address + offset

    def aword(self, index) -> int:
        return self.words_address + 4 * index

    @staticmethod
    def _share(w):
        """A chip's share with a pool column on every chip (zero where it has none), so that the 32 chips' unit
        lists are the same."""
        w = dict(w)
        w.setdefault("pool", torch.zeros(HIDDEN, L.TILE))
        return w

    def _group(self, build, units_of, lw, rect, hub, offsets, **kw):
        """A projection group for the whole mesh: its units on the first cores of ``rect`` (the hub aside), its hub
        buffers at arena ``offsets`` on ``hub``, its stream a mesh tensor with a shard per chip."""
        fmt = self.fmt
        shards, rows = [], 0
        streams = []
        for chip in range(self.mesh.get_num_devices()):
            streams.append(P.unit_stream(units_of(self.chip_share(lw, chip)), fmt))
            rows = max(rows, streams[-1].shape[0])
        for stream in streams:
            if stream.shape[0] < rows:
                stream = torch.cat((stream, torch.zeros(rows - stream.shape[0], stream.shape[1])), dim=0)
            shards.append(P.host_shard(stream, fmt))
        weights = P.mesh_stream(self.mesh, shards)
        share = self.chip_share(lw, 0)
        n_units = len(units_of(share))
        cores = [c for c in rect_cores(rect) if c != tuple(hub)][:n_units]
        (x0, y0), (x1, y1) = rect
        prog = build(
            self.mesh, share, cores=cores, hub=tuple(hub), rect=(x0, y0, x1, y1),
            hub_buffers={k: self.at(v) for k, v in offsets.items()}, weights=weights, **self.proj_kw, **kw,
        )
        need = prog.hub_buffer_bytes()
        spans = sorted((offsets[k], offsets[k] + need[k], k) for k in need if not (k == "stat" and offsets[k] == offsets["out"]))
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), f"hub buffers overlap: {spans}"
        prog.offsets = dict(offsets)
        return prog

    def _check_cores(self):
        site = {(c.x, c.y) for c in self.site.cores}
        roles = {
            "pre": set(rect_cores(PRE_RECT)),
            "query": set(rect_cores(QUERY_RECT)),
            "sender": {SENDER},
            "site": site,
        }
        names = list(roles)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                assert not (roles[a] & roles[b]), f"core roles overlap: {a} and {b}: {roles[a] & roles[b]}"

    # ------------------------------------------------------------------------------------------ weights
    def chip_share(self, lw, chip):
        return self._share(L.chip_weights(lw, chip))

    def set_weights(self, lw: L.LayerWeights):
        """The layer's projections (layout.layer_weights WITHOUT the input norm's weight folded in: x arrives
        normalised) as one mesh stream per group, a shard per chip, packed on the host: a stream holds
        layout.stored(w, fmt), which the tests' "exact arithmetic on the stored weights" is taken on."""
        assert lw.full == self.full
        for prog in (self.pre, self.query):
            if prog is not None:
                ttnn.deallocate(prog.weights)
                ttnn.deallocate(prog.go)
        self.pre = self._group(
            P.pre_program, lambda w: P.pre_units(w, gate_done=1), lw, PRE_RECT, PRE_HUB,
            dict(x=A_PRE_X, out=A_PRE_OUT, stat=A_PRE_STAT, meta=A_PRE_META, status=A_PRE_STATUS), gate_done=1,
        )
        self.query = self._group(
            P.query_program, P.query_units, lw, QUERY_RECT, QUERY_HUB,
            dict(x=A_Q_X, out=A_Q_OUT, stat=A_Q_OUT, meta=A_Q_META, status=A_Q_STATUS),
        )
        self._programs = {}
        ttnn.synchronize_device(self.mesh)

    def set_site(self, sites, site_index, gamma):
        """``sites`` [(fn, base, scale), ...]: the iHC sites in the DRAM table (``site_index``: this layer's
        attention site), ``gamma``: the input norm's weight [6144]."""
        self.site_index = site_index
        self.table = self.site.site_table(sites)
        self.gamma = self.site.gamma_to_device(gamma)
        self._programs = {}
        ttnn.synchronize_device(self.mesh)

    # ------------------------------------------------------------------------------------------ program P1
    def noc_word(self, core) -> int:
        return self.t.noc_word(core)

    def _all_routes(self, coord):
        """From ``coord`` to every other chip that takes part: the four mesh branches, or unicasts on a part of
        the mesh."""
        topo = self.topo
        rows, cols = topo.mesh_shape
        if topo.whole_mesh and rows > 1 and cols > 1:
            return mesh_branches(topo.mesh_shape, coord)
        others = [c for c in topo.chips if c != tuple(coord)]
        assert len(others) <= cl.PACKET_HEADERS_PER_RISC
        return [unicast(c) for c in others]

    def _norm_out(self):
        sender, staging, ready, bit = self.t.x_source_args()
        return NormOut(
            gamma=self.gamma,
            xn=self.xn,
            sender=sender,
            staging=staging,
            ready=ready,
            ready_bit=bit,
            gather=self.t.word_address(tp.W_GATHER),
            status=self.t.word_address(tp.W_STATUS),
            wait_limit=self.t.wait_limit,
            stamps=self.t.word_address(tp.W_STAMP) if self.timing else 0,
        )

    def _wrap_hub(self, prog, desc, source, extra_rt, named_ct=()):
        hub = desc.kernels[0]
        assert str(hub.kernel_source).endswith("proj_hub.cpp"), hub.kernel_source
        hub.kernel_source = str(KERNEL_DIR / source)
        hub.defines = list(hub.defines) + self.defines
        hub.compiler_include_paths = self.include_paths
        if named_ct:
            hub.named_compile_time_args = list(named_ct)
        a = prog.hub_addr
        hub.runtime_args[prog.hub.x][prog.hub.y] = [a["x"], a["meta"], a["status"], prog.go.buffer_address()] + list(extra_rt)

    def _p1_chip(self, coord, post):
        topo, t = self.topo, self.t
        coord = tuple(coord)
        chip, root = topo.chip(coord), coord == topo.root
        present = len(topo.chips)
        ready = t.word_address(tp.W_READY)
        sender = Sender(
            self.mesh, coord, SENDER, ready, self.wait_limit, parse_page=self.at(A_PARSE) if self.parse_only else None
        )
        if root:
            t.broadcast_op(sender)
        routes = self._all_routes(coord)
        op_qa = sender.op(
            self.at(A_XA), 2 * ROW_TILE, 2 * ROW_TILE, QUERY_HUB, self.at(A_Q_X) + 2 * chip * ROW_TILE,
            self.aword(W_QA), routes, own=True,
        )
        op_stat = sender.op(
            self.at(A_XA) + 2048, STAT_PAGE, STAT_PAGE, QUERY_HUB, self.at(A_Q_LANES) + chip * STAT_PAGE,
            self.aword(W_LANES), routes, own=True,
        )
        op_x3 = sender.op(
            self.at(A_X3), QUERY_OUT, min(t.chunk, QUERY_OUT), MERGE[chip // 4],
            self.at(A_M_QUERY) + (chip % 4) * QUERY_OUT, self.aword(W_QARR), routes, own=True,
        )

        desc = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
        io = []
        # the pre group
        d, _ = self.pre.descriptor()
        self._wrap_hub(
            self.pre, d, "attn_pre_hub.cpp",
            [self.pre.done_units(0), self.pre.done_address(0), self.at(A_PRE_OUT), self.at(A_PRE_STAT),
             self.noc_word(SENDER), self.at(A_XA), ready, Sender.bit(op_qa) | Sender.bit(op_stat), 0],
        )
        desc.kernels = list(desc.kernels) + list(d.kernels)
        desc.cbs = list(desc.cbs) + list(d.cbs)
        io += [self.pre.weights, self.pre.go]
        # the query group, and the lane sum on its hub core
        d, _ = self.query.descriptor()
        self._wrap_hub(
            self.query, d, "attn_query_hub.cpp",
            [self.query.done_units(0), self.query.done_address(0), self.at(A_Q_OUT), QUERY_OUT, present,
             self.rope.buffer_address(), P.Q_A_TILES, self.noc_word(SENDER), self.at(A_X3), ready, Sender.bit(op_x3)],
            named_ct=[("cb_land", CB_LAND), ("cb_sum", CB_SUM), ("land_pages", CHIPS)],
        )
        hub_set = tp.core_set([QUERY_HUB])
        land = ttnn.cb_descriptor_from_sharded_tensor(
            CB_LAND, ttnn.get_device_tensors(self.arena)[chip], address_offset=A_Q_LANES, total_size=CHIPS * STAT_PAGE
        )
        land.core_ranges = hub_set
        f32 = lambda cb: [ttnn.CBFormatDescriptor(buffer_index=cb, data_format=ttnn.float32, page_size=STAT_PAGE)]
        land.format_descriptors = f32(CB_LAND)
        total = ttnn.CBDescriptor(total_size=STAT_PAGE, core_ranges=hub_set, format_descriptors=f32(CB_SUM))
        compute = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[CB_LAND] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute.unpack_to_dest_mode = modes
        lane_sum = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "attn_lane_sum.cpp"),
            core_ranges=hub_set,
            compile_time_args=[CB_LAND, CB_SUM, CHIPS],
            config=compute,
            compiler_include_paths=self.include_paths,
        )
        desc.kernels = list(desc.kernels) + list(d.kernels) + [lane_sum]
        desc.cbs = list(desc.cbs) + list(d.cbs) + [land, total]
        io += [self.query.weights, self.query.go]
        if root:
            s_io, s_desc = self.site.program(
                self.streams, f=self.f if post else None, params=SiteRef(self.table, self.site_index), y=self.y,
                norm_out=self._norm_out(),
            )
            desc.kernels = list(desc.kernels) + list(s_desc.kernels)
            desc.cbs = list(desc.cbs) + list(s_desc.cbs)
            desc.semaphores = list(desc.semaphores) + list(s_desc.semaphores)
            io += s_io
        if self.timing and not root:  # measurement: when the last chip of each head group has landed its queries
            rt = ttnn.RuntimeArgs()
            for g, (x, y) in enumerate(MERGE):
                rt[x][y] = [sum(1 for c in topo.chips if topo.chip(c) // 4 == g)]
            desc.kernels = list(desc.kernels) + [
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "attn_watch.cpp"),
                    core_ranges=rect_set((MERGE[0], MERGE[-1])),
                    runtime_args=rt,
                    defines=self.defines,
                    config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
                    compiler_include_paths=self.include_paths,
                )
            ]
        sender.finish(desc)
        self.parsed[("p1", coord)] = sender.parsed
        return desc, io

    def read_parsed(self, coord, n):
        """The first ``n`` words of a chip's sender parse page."""
        raw = self.arena_bytes(self.read_arena(coord), SENDER, A_PARSE, 4 * n)
        return [int(v) for v in np.frombuffer(raw, dtype=np.uint32)]

    def p1(self, post=False):
        """(io tensors, MeshProgramDescriptor) of P1. post: the root's leading iHC pass also does the post-mix of
        the F in the site's F tensor (the sublayer before)."""
        key = ("p1", post)
        if key not in self._programs:
            assert self.pre is not None and self.table is not None, "set_weights and set_site first"
            mesh_desc = ttnn.MeshProgramDescriptor()
            io = [self.arena, self.words, self.rope] + self.t.io()
            for coord in self.topo.chips:
                desc, chip_io = self._p1_chip(coord, post)
                io += chip_io
                mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = desc
            unique = []
            for tensor in io + [self.f]:
                if not any(tensor is u for u in unique):
                    unique.append(tensor)
            self._programs[key] = (unique, mesh_desc)
        return self._programs[key]

    def run_p1(self, post=False):
        io, desc = self.p1(post)
        (ttnn.experimental.prepare_generic_op if is_mock() else ttnn.generic_op)(io, desc)

    # ------------------------------------------------------------------------------------------ host side
    def _replicated(self, data, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
        return ttnn.from_torch(data, dtype=dtype, layout=layout, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))

    def set_streams(self, x):
        """[8, 4, 6144] -> the root's streams (written to every chip: only the root's are used)."""
        pages = ihc_layout.streams_to_pages(x).reshape(1, 1, 32, -1)
        ttnn.copy_host_to_device_tensor(self._replicated(pages, ttnn.float32, ttnn.TILE_LAYOUT), self.streams)

    def set_f(self, f):
        pages = ihc_layout.rows_to_pages(f).reshape(1, 1, 32, -1)
        ttnn.copy_host_to_device_tensor(self._replicated(pages, ttnn.bfloat16, ttnn.TILE_LAYOUT), self.f)

    def set_rope(self, cos, sin):
        """The interleaved RoPE tables of the 8 rows' positions ([8, 64] each, tt/frames.py rope_tables)."""
        tiles = L.to_row_tiles(torch.cat((L.rope_tile(cos), L.rope_tile(sin)), dim=1))
        ttnn.copy_host_to_device_tensor(self._replicated(tiles, ttnn.bfloat16), self.rope)

    def _core_index(self, core) -> int:
        return core[1] * self.grid[0] + core[0]

    def read_arena(self, coord) -> np.ndarray:
        """A chip's arena as bytes [cores, ARENA_BYTES]; core (x, y) is row y * grid_x + x."""
        ttnn.synchronize_device(self.mesh)
        t = ttnn.to_torch(ttnn.get_device_tensors(self.arena)[self.topo.chip(coord)])
        return t.to(torch.int32).numpy().astype(np.uint32).reshape(self.grid[0] * self.grid[1], ARENA_BYTES // 4).view(np.uint8)

    def arena_bytes(self, image, core, offset, nbytes) -> bytes:
        return image[self._core_index(core), offset : offset + nbytes].tobytes()

    def write_arena(self, updates):
        """updates: {(coord, core): [(offset, bytes), ...]}. Overwrites the whole arena of every chip (ranges not
        named keep what earlier calls of this function wrote, zero otherwise): a host write, mesh idle, for
        bring-up rungs only."""
        chips = self.mesh.get_num_devices()
        cores = self.grid[0] * self.grid[1]
        if self._shadow is None:
            self._shadow = {}
        for (coord, core), items in updates.items():
            image = self._shadow.setdefault(self.topo.chip(coord), np.zeros((cores, ARENA_BYTES), dtype=np.uint8))
            for offset, raw in items:
                image[self._core_index(core), offset : offset + len(raw)] = np.frombuffer(bytes(raw), dtype=np.uint8)
        zero = None
        shards = []
        for chip in range(chips):
            if chip in self._shadow:
                data = torch.from_numpy(self._shadow[chip].view(np.int32).reshape(-1, 256).copy())
            else:
                zero = torch.zeros(cores * ARENA_BYTES // 1024, 256, dtype=torch.int32) if zero is None else zero
                data = zero
            shards.append(ttnn.from_torch(data, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT))
        ttnn.synchronize_device(self.mesh)
        ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(shards, self.mesh.shape), self.arena)
        ttnn.synchronize_device(self.mesh)

    def read_words(self) -> dict:
        ttnn.synchronize_device(self.mesh)
        tensors = ttnn.get_device_tensors(self.words)
        return {
            c: ttnn.to_torch(tensors[self.topo.chip(c)]).reshape(-1, A_WORDS).to(torch.int64) & 0xFFFFFFFF
            for c in self.topo.chips
        }

    def status(self, p1_only=False) -> dict:
        """Everything that is not at rest after a run: the transport's words and this piece's words of every chip
        that takes part. Empty when the run completed. p1_only: P1 ran alone, so the arrivals of X3 are still
        counted on the landing cores (P2's relays take them): each must be the number of chips of its head group
        that take part."""
        out = dict(self.t.status())
        landed = {}
        for c in self.topo.chips:
            g = self.topo.chip(c) // 4
            landed[g] = landed.get(g, 0) + 1
        for coord, words in self.read_words().items():
            for i in range(words.shape[0]):
                core = (i % self.grid[0], i // self.grid[0])
                want = {W_QARR: landed.get(MERGE.index(core), 0)} if p1_only and core in MERGE else {}
                bad = {w: hex(int(words[i][w])) for w in REST_WORDS if int(words[i][w]) != want.get(w, 0)}
                if bad:
                    out[(coord, core, "attn")] = bad
        return out

    def reset_words(self):
        """This piece's words to zero (after P1 ran alone: the X3 arrivals nobody took)."""
        zeros = torch.zeros(self.grid[0] * self.grid[1], A_WORDS, dtype=torch.int32)
        ttnn.synchronize_device(self.mesh)
        ttnn.copy_host_to_device_tensor(self._replicated(zeros, ttnn.uint32), self.words)
        ttnn.synchronize_device(self.mesh)

    def proj_status(self, image, prog):
        """A group's status words (uint32) from a chip's arena image."""
        raw = self.arena_bytes(image, (prog.hub.x, prog.hub.y), prog.offsets["status"], 4 * P.STATUS_WORDS)
        return [int(v) for v in np.frombuffer(raw, dtype=np.uint32)]

    def reset(self):
        """After a run that left a status: every word to zero (transport, this piece, the groups' go words)."""
        self.t.reset()
        zeros = torch.zeros(self.grid[0] * self.grid[1], A_WORDS, dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(self._replicated(zeros, ttnn.uint32), self.words)
        for prog in (self.pre, self.query):
            (x0, y0), (x1, y1) = PRE_RECT if prog is self.pre else QUERY_RECT
            go = torch.zeros((x1 - x0 + 1) * (y1 - y0 + 1), 16, dtype=torch.int32)
            ttnn.copy_host_to_device_tensor(self._replicated(go, ttnn.uint32), prog.go)
        ttnn.synchronize_device(self.mesh)

    def read_root(self):
        """What the root's site holds: y [8, 6144] fp32, 1 / RMS [8], x [8, 6144] (the BF16 it broadcast), F."""
        root = self.topo.chip(self.topo.root)
        m = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[root]).float()[0, 0]
        rows = lambda t: ihc_layout.pages_to_rows(m(t))
        stat = ihc_layout.stat_from_page(m(self.site.stat)[:, :32])
        return {"y": rows(self.y), "inv_rms": stat, "x": rows(self.xn), "f": rows(self.f)}

    def read_streams(self):
        root = self.topo.chip(self.topo.root)
        return ihc_layout.pages_to_streams(ttnn.to_torch(ttnn.get_device_tensors(self.streams)[root]).float()[0, 0])

    def read_p1(self, coord, image=None):
        """A chip's P1 buffers from its arena: x as it arrived [8, 6144]; the pre group's output (q_a [8, 64], pool
        [8, 32], gate [8, 512]) and lane sums [8, 8]; the query hub's x buffer (q_a whole [8, 2048]) and the lane
        landing [32 chips, 8, 8]; the query group's output [2 heads, 8, 576]; the head group's query landing on the
        merge core [4 chips, 2 heads, 8, 576]."""
        image = self.read_arena(coord) if image is None else image
        tiles = lambda core, off, n: L.from_row_tiles(bytes_bf16(self.arena_bytes(image, core, off, n * ROW_TILE), (n, ROW_TILE // 2)))
        pre_out = tiles(PRE_HUB, A_PRE_OUT, P.PRE_IDX)
        stat = bytes_f32(self.arena_bytes(image, PRE_HUB, A_PRE_STAT, 2 * ROW_TILE)).reshape(2, L.ROWS, 16)
        lanes = bytes_f32(self.arena_bytes(image, QUERY_HUB, A_Q_LANES, CHIPS * STAT_PAGE)).reshape(CHIPS, 4, 16, 16)
        q_out = tiles(QUERY_HUB, A_Q_OUT, L.HEADS_PER_CHIP * P.LAT_TILES)
        group = self.topo.chip(coord) // 4
        landing = tiles(MERGE[group], A_M_QUERY, 4 * L.HEADS_PER_CHIP * P.LAT_TILES)
        return {
            "x": tiles(PRE_HUB, A_PRE_X, P.PRE_HIDDEN_TILES),
            "q_a": pre_out[:, : 2 * L.TILE],
            "pool": pre_out[:, P.PRE_POOL * L.TILE : P.PRE_GATE * L.TILE],
            "gate": pre_out[:, P.PRE_GATE * L.TILE : P.PRE_IDX * L.TILE],
            "lanes": stat[0, :, 0::2],
            "q_a_all": tiles(QUERY_HUB, A_Q_X, P.Q_A_TILES),
            "lanes_all": lanes[:, 0, : L.ROWS, 0::2],
            "q_lat": q_out.reshape(L.ROWS, L.HEADS_PER_CHIP, L.LATENT).permute(1, 0, 2),
            "q_landing": landing.reshape(L.ROWS, 4, L.HEADS_PER_CHIP, L.LATENT).permute(1, 2, 0, 3),
            "status": {"pre": self.proj_status(image, self.pre), "query": self.proj_status(image, self.query)},
        }

    def xa_prefill(self, coord, q_a, lanes):
        """What an ABSENT chip ``coord`` would have landed in Xa, as arena updates for every chip that takes part:
        its q_a tiles [8, 64] (BF16 values) and its lane sums [8, 8] (fp32)."""
        chip = self.topo.chip(coord)
        page = torch.zeros(4, 16, 16)
        page[0, : L.ROWS, 0::2] = lanes.float()
        items = [
            (A_Q_X + 2 * chip * ROW_TILE, bf16_bytes(L.to_row_tiles(q_a))),
            (A_Q_LANES + chip * STAT_PAGE, page.numpy().astype(np.float32).tobytes()),
        ]
        return {(c, QUERY_HUB): list(items) for c in self.topo.chips}

    def l1_bytes(self) -> int:
        return ttnn.get_memory_view(self.mesh, ttnn.BufferType.L1).total_bytes_allocated_per_bank
