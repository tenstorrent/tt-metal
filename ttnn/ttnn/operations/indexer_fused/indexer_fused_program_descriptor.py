# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""indexer_fused: one MeshProgramDescriptor (one program per chip) for regime R0 of op_design.md.

Per chip, on the compute grid (gx x gy, 11 x 10 on Blackhole):
  row 0      qr injector (0, 0), [wk | weights_proj] injector (gx - 1, 0), 2 * L port cores (centred)
  Q group    the Q_GRID rectangle at (0, 1): q = heads(qr @ wq_b), columns split, qr multicast by the injector
  A group    the cells right of the Q rectangle: hidden row bands, k / w partials ([wk | wp] multicast), the
             rows-scattered chain exchange through the ports, key LayerNorm + cache write, head weights write
Every block knob below is a single host constant; CB sizes, trip counts and the grid derive from them.
"""

from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# ---- Blocking-model knobs (op_design.md, Blocking Model) -------------------------------------------------------
Q_GRID = (8, 8)  # Q rectangle (x, y) at logical (0, 1): num_q_cores = 64
KB_Q_MAX = 8  # q_k block (tiles); the largest divisor of Kt_q <= this
KB_A_MAX = 14  # hs_k block (tiles); the largest divisor of Kt_a <= this
DEPTH_Q = 2  # cb_qr_block / cb_wqb_block depth (K-blocks)
DEPTH_A = 2  # cb_wk_block / cb_wp_block depth (K-blocks)
DEPTH_PORT = 8  # cb_port_stage / cb_port_desc depth (entries)
EXCHANGE_DTYPE = ttnn.bfloat16  # chain entries on the fabric (partials MAY travel in bf16; sums are fp32)
MAILBOX_SLOT_BYTES = 16
META_STRIDE = 64  # one position word per 64 B (DRAM read alignment)
DESC_BYTES = 32
L1_RESERVE = 64 * 1024  # L1 headroom left for buffers this op does not own
D = 128

# ---- CB indices (semantic) ----------------------------------------------------------------------------------
CB_QR_BLOCK, CB_WQB_BLOCK, CB_Q_INTERM, CB_Q_OUT = 0, 1, 2, 3
CB_HIDDEN_BAND, CB_WK_BLOCK, CB_WP_BLOCK, CB_META = 4, 5, 6, 7
CB_GAMMA, CB_BETA, CB_REDUCE_SCALER = 8, 9, 10
CB_LAND_K_FWD, CB_LAND_K_BWD, CB_LAND_W_FWD, CB_LAND_W_BWD = 11, 12, 13, 14
CB_K_PARTIAL, CB_W_PARTIAL, CB_KW_SEND = 15, 16, 17
CB_K_SUM, CB_K_CENT, CB_K_SQ, CB_LN_STAT, CB_K_CACHE, CB_WEIGHTS_OUT, CB_META_WRITER = 18, 19, 20, 21, 22, 23, 24
CB_PORT_STAGE, CB_PORT_DESC, CB_PORT_META = 25, 26, 27

FWD, BWD = 0, 1


def _largest_divisor_le(n, cap):
    return max(d for d in range(1, min(n, cap) + 1) if n % d == 0)


def _crs(cores):
    out = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[0])])
    for c in cores[1:]:
        out = out.merge(ttnn.CoreRangeSet([ttnn.CoreRange(c, c)]))
    return out


def _rect(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def _f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _hash(key):
    return int.from_bytes(hashlib.sha1(repr(key).encode()).digest()[:8], "little") >> 1


def tp_groups(mesh_shape, sp_axis):
    """{coord: (s, t)} and the TP groups (lists of coords ordered by t)."""
    tp_axis = 1 - sp_axis
    R, C = mesh_shape
    st = {}
    for r in range(R):
        for c in range(C):
            st[(r, c)] = ((r, c)[sp_axis], (r, c)[tp_axis])
    sp, G = mesh_shape[sp_axis], mesh_shape[tp_axis]
    groups = [[None] * G for _ in range(sp)]
    for coord, (s, t) in st.items():
        groups[s][t] = coord
    return st, groups


def _node(mesh, coord):
    return mesh.get_fabric_node_id(ttnn.MeshCoordinate(*coord))


_LINK_CACHE = {}


def discover_links(mesh, sp_axis, ring):
    """Links usable on every hop of every TP group (L_disc); raises ValueError if a needed hop has none."""
    key = (id(mesh), sp_axis, ring)
    if key not in _LINK_CACHE:
        _, groups = tp_groups(tuple(mesh.shape), sp_axis)
        G = len(groups[0])
        n = None
        for grp in groups:
            hops = [(grp[t], grp[t + 1]) for t in range(G - 1)]
            if ring:
                hops.append((grp[G - 1], grp[0]))
            for a, b in hops:
                for src, dst in ((a, b), (b, a)):
                    try:
                        links = ttnn.get_forwarding_link_indices(mesh, _node(mesh, src), _node(mesh, dst))
                    except Exception as exc:  # noqa: BLE001
                        raise ValueError(f"indexer_fused: no fabric route {src} -> {dst}: {exc}") from exc
                    if not links:
                        raise ValueError(f"indexer_fused: no fabric link {src} -> {dst} (Ring needs a wrap link)")
                    n = len(links) if n is None else min(n, len(links))
        _LINK_CACHE[key] = (mesh, n or 0)
    return _LINK_CACHE[key][1]


class Plan:
    """Geometry of one call shape: every block extent and core assignment, derived from the knobs above."""

    def __init__(self, mesh, *, S, Hs, Q, H, sp_axis, ring, num_links):
        self.mesh = mesh
        self.mesh_shape = tuple(mesh.shape)
        self.sp_axis = sp_axis
        self.coords_st, self.groups = tp_groups(self.mesh_shape, sp_axis)
        self.sp, self.G = len(self.groups), len(self.groups[0])
        self.ring = bool(ring) and self.G >= 3
        self.L = num_links
        self.S, self.Hs, self.Q, self.H = S, Hs, Q, H
        self.S_t = S // 32
        self.Rb = self.S_t // self.G
        self.Kt_a, self.Kt_q = Hs // 32, Q // 32
        self.Nq_t, self.Hw = 4 * H, H // 32
        self.E = 4 + self.Hw

        grid = mesh.compute_with_storage_grid_size()
        self.gx, self.gy = grid.x, grid.y
        qx, qy = Q_GRID
        assert qx < self.gx and qy + 1 <= self.gy, "Q rectangle does not fit the grid"
        self.num_q = qx * qy
        assert self.Nq_t % self.num_q == 0, f"{self.Nq_t} q columns do not split over {self.num_q} Q cores"
        self.C = self.Nq_t // self.num_q
        self.q_cores = [ttnn.CoreCoord(x, 1 + y) for y in range(qy) for x in range(qx)]
        self.q_crs = _rect(0, 1, qx - 1, qy)
        self.kb_a = _largest_divisor_le(self.Kt_a, KB_A_MAX)

        # A cells: the region right of the Q rectangle, rows 1 .. gy - 1, column-major.
        a_x0, a_h = qx, self.gy - 1
        a_cells_max = (self.gx - a_x0) * a_h
        self.R = -(-self.S_t // min(self.S_t, a_cells_max))
        used = -(-self.S_t // self.R)
        aw = -(-used // a_h)
        ah = -(-used // aw)
        self.cells = [ttnn.CoreCoord(a_x0 + c // ah, 1 + c % ah) for c in range(aw * ah)]
        self.cells_crs = _rect(a_x0, 1, a_x0 + aw - 1, ah)
        self.num_cells = len(self.cells)
        assert self.R <= self.Rb, "a cell's rows must not span more than two TP ranks (chain ordering)"

        self.qr_injector = ttnn.CoreCoord(0, 0)
        self.kw_injector = ttnn.CoreCoord(self.gx - 1, 0)
        x0 = self.gx // 2 - self.L
        self.ports = {(d, l): ttnn.CoreCoord(x0 + 2 * l + d, 0) for l in range(self.L) for d in (FWD, BWD)}
        self.ports_crs = _crs(list(self.ports.values()))
        self.mailbox_slots = -(-self.num_cells // self.L)
        self.slot_tiles = max(4, self.Hw)

        # L1 budget per core: the CB region below this op's persistent L1 buffers (exchange scratch, mailbox).
        x_tile = ttnn.tile_size(EXCHANGE_DTYPE)
        self.scratch_shard_bytes = 3 * self.R * self.E * x_tile
        free_l1 = ttnn.get_memory_view(mesh, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
        budget = free_l1 - L1_RESERVE - self.scratch_shard_bytes - self.mailbox_slots * MAILBOX_SLOT_BYTES
        # Mechanism cap (op_design.md): kb_q is the largest divisor of Kt_q <= KB_Q_MAX whose Q footprint fits.
        bf16, bf8, f32 = (ttnn.tile_size(d) for d in (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32))

        def q_bytes(kb):
            return DEPTH_Q * kb * (self.Rb * bf16 + self.C * bf8) + self.Rb * self.C * (f32 + bf8)

        fits = [d for d in range(1, KB_Q_MAX + 1) if self.Kt_q % d == 0 and q_bytes(d) <= budget]
        if not fits:
            raise ValueError(f"indexer_fused: the Q block (Rb={self.Rb}, C={self.C}) does not fit L1")
        self.kb_q = max(fits)
        a_bytes = (
            self.R * self.Kt_a * bf16
            + DEPTH_A * self.kb_a * (4 * bf8 + self.Hw * bf16)
            + self.R * 4 * f32 * 4
            + self.R * self.Hw * (f32 + bf16)
            + self.R * (f32 + 4 * bf8)
            + 9 * bf16
        )
        if a_bytes > budget:
            raise ValueError(f"indexer_fused: the A band (R={self.R}, Kt_a={self.Kt_a}) does not fit L1")

    def rows_of(self, c):
        r0 = c * self.R
        return r0, max(0, min(self.R, self.S_t - r0))

    def neighbours(self, coord):
        """(fwd coord or None, bwd coord or None) along this chip's TP group."""
        s, t = self.coords_st[coord]
        grp = self.groups[s]
        if self.ring:
            return grp[(t + 1) % self.G], grp[(t - 1) % self.G]
        return (grp[t + 1] if t + 1 < self.G else None), (grp[t - 1] if t > 0 else None)


class Resources:
    """Persistent per-(mesh, plan) state: the exchange scratch on the A cells (send entries + four landing zones at
    the same L1 address on every chip), the port mailboxes, the arrival counters and the ready counters. Created once
    (zeroed, one synchronize); every call re-arms what it consumed."""

    def __init__(self, plan: Plan):
        import torch  # host-side only

        mesh = plan.mesh
        R, E, Hw = plan.R, plan.E, plan.Hw
        self.x_tile = ttnn.tile_size(EXCHANGE_DTYPE)
        tiles = 3 * R * E
        self.off_send = 0
        self.off_land = {
            (0, FWD): R * E,
            (0, BWD): R * E + 4 * R,
            (1, FWD): R * E + 8 * R,
            (1, BWD): R * E + 8 * R + Hw * R,
        }
        mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(plan.cells_crs, (tiles * 32, 32), ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.scratch = ttnn.from_torch(
            torch.zeros(plan.num_cells * tiles * 32, 32),
            dtype=EXCHANGE_DTYPE,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=mc,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        words = plan.mailbox_slots * MAILBOX_SLOT_BYTES // 4
        n_ports = len(plan.ports)
        mb_mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(plan.ports_crs, (1, words), ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.mailbox = ttnn.from_torch(
            torch.zeros(n_ports, words, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=mb_mc,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.arrive_sems = [ttnn.create_global_semaphore(mesh, plan.cells_crs, 0) for _ in range(4)]
        self.ready_sem = ttnn.create_global_semaphore(mesh, plan.ports_crs, 0)
        ttnn.synchronize_device(mesh)  # every counter is zero before any chip's first call increments a neighbour's

    def release(self):
        ttnn.deallocate(self.scratch)
        ttnn.deallocate(self.mailbox)
        self.arrive_sems = []
        self.ready_sem = None

    @property
    def scratch_addr(self):
        return int(self.scratch.buffer_address())

    def landing_addr(self, part, d):
        return self.scratch_addr + self.off_land[(part, d)] * self.x_tile

    @property
    def send_addr(self):
        return self.scratch_addr + self.off_send * self.x_tile

    @property
    def arrive_addrs(self):
        """[(k, fwd), (k, bwd), (w, fwd), (w, bwd)]"""
        return [int(ttnn.get_global_semaphore_address(s)) for s in self.arrive_sems]

    @property
    def ready_addr(self):
        return int(ttnn.get_global_semaphore_address(self.ready_sem))

    @property
    def mailbox_addr(self):
        return int(self.mailbox.buffer_address())


def _cb(idx, dtype, pages, crs, page_size=None):
    page = page_size or ttnn.tile_size(dtype)
    return ttnn.CBDescriptor(
        total_size=pages * page,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page)],
    )


def _ta(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _subblock(rows, cols, limit):
    sb_w = _largest_divisor_le(cols, limit)
    sb_h = _largest_divisor_le(rows, max(1, limit // sb_w))
    return sb_h, sb_w


def _dm(risc, noc):
    return ttnn.DataMovementConfigDescriptor(processor=risc, noc=noc)


def create_mesh_program_descriptor(
    plan: Plan,
    res: Resources,
    *,
    hidden,
    qr,
    wk,
    gamma,
    beta,
    wq_b,
    wp,
    cache,
    slot,
    kv,
    valid,
    q_out,
    w_out,
    layer_idx,
    num_layers,
    epsilon,
    math_fidelity,
    fp32_dest_acc_en,
):
    mesh = plan.mesh
    R, Hw, E = plan.R, plan.Hw, plan.E
    tile = ttnn.tile_size
    bf16, bf8, f32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32
    q_inj_crs = _crs([plan.qr_injector])
    kw_inj_crs = _crs([plan.kw_injector])
    q_group = q_inj_crs.merge(plan.q_crs)
    a_group = kw_inj_crs.merge(plan.cells_crs)
    pos_page = int(kv.buffer_aligned_page_size())
    virt = lambda c: mesh.worker_core_from_logical_core(c)
    q_interm_dtype = f32 if fp32_dest_acc_en else bf16
    q_dest_limit = 4 if fp32_dest_acc_en else 8
    q_sb_h, q_sb_w = _subblock(plan.Rb, plan.C, q_dest_limit)
    num_kb_q = plan.Kt_q // plan.kb_q
    eps_bits = _f32_bits(epsilon)
    T_local_tiles = int(cache.shape[2]) // 32
    payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
    arrive = res.arrive_addrs

    # port reader: position scratch + per served cell (x, y, count, served) + per entry (src, bytes, landing, sem)
    port_meta_bytes = META_STRIDE + plan.mailbox_slots * 16 * (1 + 2 * R)
    cbs = [
        # Q group (+ the qr injector, whose cb_qr_block is the multicast staging slot at the same address)
        _cb(CB_QR_BLOCK, qr.dtype, DEPTH_Q * plan.Rb * plan.kb_q, q_group),
        _cb(CB_WQB_BLOCK, wq_b.dtype, DEPTH_Q * plan.kb_q * plan.C, q_group),
        _cb(CB_Q_INTERM, q_interm_dtype, plan.Rb * plan.C, q_group),
        _cb(CB_Q_OUT, bf8, plan.Rb * plan.C, q_group),
        # A group (+ the [wk | wp] injector, staging slots at the receivers' addresses)
        _cb(CB_HIDDEN_BAND, hidden.dtype, R * plan.Kt_a, a_group),
        _cb(CB_WK_BLOCK, wk.dtype, DEPTH_A * plan.kb_a * 4, a_group),
        _cb(CB_WP_BLOCK, wp.dtype, DEPTH_A * plan.kb_a * Hw, a_group),
        _cb(CB_META, ttnn.uint32, 1, a_group, page_size=META_STRIDE),
        _cb(CB_GAMMA, gamma.dtype, 4, a_group),
        _cb(CB_BETA, beta.dtype, 4, a_group),
        _cb(CB_REDUCE_SCALER, bf16, 1, a_group),
        _cb(CB_K_PARTIAL, f32, R * 4, a_group),
        _cb(CB_W_PARTIAL, f32, R * Hw, a_group),
        _cb(CB_K_SUM, f32, R * 4, a_group),
        _cb(CB_K_CENT, f32, R * 4, a_group),
        _cb(CB_K_SQ, f32, R * 4, a_group),
        _cb(CB_LN_STAT, f32, R, a_group),
        _cb(CB_K_CACHE, bf8, R * 4, a_group),
        _cb(CB_WEIGHTS_OUT, bf16, R * Hw, a_group),
        _cb(CB_META_WRITER, ttnn.uint32, 1, a_group, page_size=3 * META_STRIDE),
        # exchange scratch (persistent, same address on every chip)
        ttnn.cb_descriptor_from_sharded_tensor(
            CB_KW_SEND, res.scratch, res.off_send * res.x_tile, R * E * res.x_tile, plan.cells_crs
        ),
    ]
    for (part, d), idx in (
        ((0, FWD), CB_LAND_K_FWD),
        ((0, BWD), CB_LAND_K_BWD),
        ((1, FWD), CB_LAND_W_FWD),
        ((1, BWD), CB_LAND_W_BWD),
    ):
        n = R * (4 if part == 0 else Hw)
        cbs.append(
            ttnn.cb_descriptor_from_sharded_tensor(
                idx, res.scratch, res.off_land[(part, d)] * res.x_tile, n * res.x_tile, plan.cells_crs
            )
        )
    cbs += [
        _cb(CB_PORT_STAGE, EXCHANGE_DTYPE, DEPTH_PORT * plan.slot_tiles, plan.ports_crs),
        _cb(CB_PORT_DESC, ttnn.uint32, DEPTH_PORT, plan.ports_crs, page_size=DESC_BYTES),
        _cb(CB_PORT_META, ttnn.uint32, 1, plan.ports_crs, page_size=port_meta_bytes),
    ]

    geo_ct = [plan.S_t, plan.Rb, plan.G, int(plan.ring), plan.sp, plan.S]
    port_coords = []
    for l in range(plan.L):
        for d in (FWD, BWD):
            v = virt(plan.ports[(d, l)])
            port_coords += [v.x, v.y]
    cell_coords = []
    for c in plan.cells:
        v = virt(c)
        cell_coords += [v.x, v.y]

    mesh_desc = ttnn.MeshProgramDescriptor()
    for coord, (s, t) in sorted(plan.coords_st.items()):
        program = ttnn.ProgramDescriptor()
        program.cbs = cbs
        fwd_peer, bwd_peer = plan.neighbours(coord)
        peers = {FWD: fwd_peer, BWD: bwd_peer}

        # ---- Q group ----
        qr_inj = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "qr_injector.cpp"),
            core_ranges=q_inj_crs,
            compile_time_args=[CB_QR_BLOCK, plan.Rb, plan.kb_q, plan.Kt_q, tile(qr.dtype), DEPTH_Q] + _ta(qr),
            common_runtime_args=[qr.buffer_address()],
            config=_dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0),
        )
        q_rt = ttnn.RuntimeArgs()
        for i, c in enumerate(plan.q_cores):
            q_rt[c.x][c.y] = [i * plan.C]
        q_reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "q_reader.cpp"),
            core_ranges=plan.q_crs,
            compile_time_args=[
                CB_QR_BLOCK,
                CB_WQB_BLOCK,
                plan.Rb,
                plan.kb_q,
                plan.C,
                plan.Kt_q,
                plan.Nq_t,
                tile(wq_b.dtype),
            ]
            + _ta(wq_b),
            common_runtime_args=[wq_b.buffer_address()],
            runtime_args=q_rt,
            config=_dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0),
        )
        q_compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "q_compute.cpp"),
            core_ranges=plan.q_crs,
            compile_time_args=[
                CB_QR_BLOCK,
                CB_WQB_BLOCK,
                CB_Q_INTERM,
                CB_Q_OUT,
                plan.Rb,
                plan.C,
                plan.kb_q,
                num_kb_q,
                q_sb_h,
                q_sb_w,
            ],
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=math_fidelity, fp32_dest_acc_en=fp32_dest_acc_en, math_approx_mode=False
            ),
        )
        q_writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "q_writer.cpp"),
            core_ranges=plan.q_crs,
            compile_time_args=[CB_Q_OUT, plan.Rb, plan.C, q_sb_h, q_sb_w, tile(bf8)] + _ta(q_out),
            common_runtime_args=[q_out.buffer_address()],
            runtime_args=q_rt,
            config=_dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1),
        )

        # ---- A group ----
        kw_inj = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "wkwp_injector.cpp"),
            core_ranges=kw_inj_crs,
            compile_time_args=[
                CB_WK_BLOCK,
                CB_WP_BLOCK,
                plan.kb_a,
                plan.Kt_a,
                Hw,
                tile(wk.dtype),
                tile(wp.dtype),
                DEPTH_A,
            ]
            + _ta(wk)
            + _ta(wp),
            common_runtime_args=[wk.buffer_address(), wp.buffer_address()],
            config=_dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0),
        )
        a_rt = ttnn.RuntimeArgs()
        w_rt = ttnn.RuntimeArgs()
        for c, core in enumerate(plan.cells):
            r0, rows = plan.rows_of(c)
            a_rt[core.x][core.y] = [r0, rows]
            w_rt[core.x][core.y] = [r0, rows, c]
        a_reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "indexer_fused_reader.cpp"),
            core_ranges=plan.cells_crs,
            compile_time_args=[
                CB_HIDDEN_BAND,
                CB_WK_BLOCK,
                CB_WP_BLOCK,
                CB_META,
                CB_GAMMA,
                CB_BETA,
                CB_REDUCE_SCALER,
                CB_LAND_K_FWD,
                R,
                plan.Kt_a,
                plan.kb_a,
                Hw,
            ]
            + geo_ct
            + [tile(hidden.dtype), tile(gamma.dtype), pos_page]
            + _ta(hidden)
            + _ta(gamma)
            + _ta(beta)
            + _ta(kv),
            common_runtime_args=[
                hidden.buffer_address(),
                gamma.buffer_address(),
                beta.buffer_address(),
                kv.buffer_address(),
                t,
                s,
            ]
            + arrive,
            runtime_args=a_rt,
            config=_dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0),
        )
        unpack_modes = [ttnn.UnpackToDestMode.Default] * 64
        unpack_modes[CB_K_PARTIAL] = ttnn.UnpackToDestMode.UnpackToDestFp32
        unpack_modes[CB_W_PARTIAL] = ttnn.UnpackToDestMode.UnpackToDestFp32
        a_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=math_fidelity, fp32_dest_acc_en=True, math_approx_mode=False)
        a_cfg.unpack_to_dest_mode = unpack_modes
        a_compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "indexer_fused_compute.cpp"),
            core_ranges=plan.cells_crs,
            compile_time_args=[
                CB_HIDDEN_BAND,
                CB_WK_BLOCK,
                CB_WP_BLOCK,
                CB_META,
                CB_GAMMA,
                CB_BETA,
                CB_REDUCE_SCALER,
                CB_LAND_K_FWD,
                CB_K_PARTIAL,
                CB_W_PARTIAL,
                CB_KW_SEND,
                CB_K_SUM,
                CB_K_CENT,
                CB_K_SQ,
                CB_LN_STAT,
                CB_K_CACHE,
                CB_WEIGHTS_OUT,
                R,
                plan.Kt_a,
                plan.kb_a,
                Hw,
                plan.S_t,
                plan.Rb,
                plan.G,
                int(plan.ring),
                eps_bits,
            ],
            common_runtime_args=[t],
            runtime_args=a_rt,
            config=a_cfg,
        )
        a_writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "indexer_fused_writer.cpp"),
            core_ranges=plan.cells_crs,
            compile_time_args=[CB_KW_SEND, CB_K_CACHE, CB_WEIGHTS_OUT, CB_META_WRITER, R, Hw]
            + geo_ct
            + [plan.L, tile(bf8), tile(bf16), pos_page, T_local_tiles, MAILBOX_SLOT_BYTES, META_STRIDE]
            + _ta(cache)
            + _ta(w_out)
            + _ta(kv),
            common_runtime_args=[
                cache.buffer_address(),
                w_out.buffer_address(),
                slot.buffer_address(),
                kv.buffer_address(),
                valid.buffer_address(),
                layer_idx,
                num_layers,
                t,
                s,
                res.mailbox_addr,
            ]
            + port_coords,
            runtime_args=w_rt,
            config=_dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1),
        )

        # Multicast channels first (their semaphore ids), then the fabric connections.
        program.semaphores = []
        mc_qr = ttnn.Mcast(
            mesh,
            ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=True),
            plan.q_crs,
            plan.num_q,
            ttnn.McastExplicitFixedSenderConfig([plan.qr_injector]),
        )
        mc_qr.attach(program, "qr", [qr_inj, q_reader], 0)
        mc_kw = ttnn.Mcast(
            mesh,
            ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=True),
            plan.cells_crs,
            plan.num_cells,
            ttnn.McastExplicitFixedSenderConfig([plan.kw_injector]),
        )
        mc_kw.attach(program, "kw", [kw_inj, a_reader], mc_qr.next_semaphore_id())

        pr_rt, ps_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        layout = []
        for (d, l), core in sorted(plan.ports.items()):
            peer = peers[d]
            active = int(peer is not None)
            pr_rt[core.x][core.y] = [d, l, active]
            if not active:
                ps_rt[core.x][core.y] = [0]
                layout.append((d, l, 0))
                continue
            opp = virt(plan.ports[(1 - d, l)])
            pn = _node(mesh, peer)
            link_ids = ttnn.get_forwarding_link_indices(mesh, _node(mesh, coord), pn)
            args = [1, res.ready_addr, opp.x, opp.y, int(pn.chip_id), int(pn.mesh_id)]
            args += list(ttnn.setup_fabric_connection(mesh, _node(mesh, coord), pn, link_ids[l], program, core))
            ps_rt[core.x][core.y] = args
            layout.append((d, l, len(args)))
        # ---- ports ----
        port_reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "port_reader.cpp"),
            core_ranges=plan.ports_crs,
            compile_time_args=[CB_PORT_STAGE, CB_PORT_DESC, CB_PORT_META, R, Hw]
            + geo_ct
            + [plan.L, res.x_tile, plan.slot_tiles, pos_page, MAILBOX_SLOT_BYTES, META_STRIDE, DEPTH_PORT]
            + _ta(kv),
            common_runtime_args=[kv.buffer_address(), t, s, res.mailbox_addr, res.send_addr]
            + [res.landing_addr(part, d) for part in (0, 1) for d in (FWD, BWD)]
            + arrive
            + [plan.num_cells]
            + cell_coords,
            runtime_args=pr_rt,
            config=_dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0),
        )
        port_sender = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "port_sender.cpp"),
            core_ranges=plan.ports_crs,
            compile_time_args=[CB_PORT_STAGE, CB_PORT_DESC, payload, plan.slot_tiles, res.x_tile, DEPTH_PORT],
            runtime_args=ps_rt,
            config=_dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1),
        )

        program.kernels = [qr_inj, q_reader, q_compute, q_writer, kw_inj, a_reader, a_compute, a_writer]
        program.kernels += [port_reader, port_sender]
        program.custom_program_hash = _hash(
            (
                "indexer_fused",
                coord,
                plan.mesh_shape,
                plan.sp_axis,
                plan.S,
                plan.Hs,
                plan.Q,
                plan.H,
                plan.ring,
                plan.L,
                str(hidden.dtype),
                str(wk.dtype),
                str(wq_b.dtype),
                str(math_fidelity),
                fp32_dest_acc_en,
                eps_bits,
                T_local_tiles,
                tuple(layout),
                Q_GRID,
                KB_Q_MAX,
                KB_A_MAX,
                DEPTH_Q,
                DEPTH_A,
                DEPTH_PORT,
                str(EXCHANGE_DTYPE),
            )
        )
        r, c = coord
        mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    return mesh_desc
