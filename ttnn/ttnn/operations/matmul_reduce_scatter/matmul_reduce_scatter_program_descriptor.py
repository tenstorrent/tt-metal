# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — the plan and the MeshProgramDescriptor (one program per chip, one generic_op dispatch).

Ring (cluster_axis 1, G chips, Ring topology, scatter_dim -1), op_design.md "Block schedule":
  col-pair i (0 .. G*Q - 1): ring step t = i // Q, q = i % Q, direction d = q % 2 (0 East, 1 West), c = q // 2.
  East: owner (s - 1 - t) mod G, columns owner*Bw + 2c ..; West: owner (s + 1 + t) mod G, columns owner*Bw + half + 2c.
  Step 0 starts a chain, steps 1 .. G-2 relay, step G-1 is the own block.
Matmul grid C x R (11 x 10 on a 12 x 10 worker grid): grid column g computes col-pairs g, g + C, ...; grid row r
holds output rows r*rh ... A is resident (rotating row multicast), W streams per col-pair (rotating column multicast).
Ports (one per direction and link) sit in the worker columns right of the matmul grid.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# Circular buffers (semantic names; the index is just a slot)
CB_A_RESIDENT = 0  # this core's A rows over the full K, resident for the call
CB_W_BLOCK = 1  # W K-rounds streamed by the column multicast
CB_ARRIVAL = 2  # landing slots for the partial sums arriving over the fabric (tensor-backed)
CB_PARTIAL_OUT = 3  # bf16 item results handed to the ports / the output writer (tensor-backed)
CB_PORT_ITEMS = 4  # port cores: one col-pair group of items in flight to the fabric

# Program semaphores. Matmul cores: 0..2 here, the two Mcast channels from 3. Port cores: one counter per grid
# column from 0 (ids are per core, so the two sets do not collide); the fabric connection takes the next free ones.
SEM_CONSUMED = 0
SEM_GROUP_DONE = 1
SEM_POLL = 2
SEM_MCAST_FIRST = 3
SEM_PORT_COL0 = 0

MAX_MATMUL_CORES = 110  # Blackhole di/dt limit for matmul work

NOC0 = ttnn.NOC.RISCV_0_default  # routes +X, then +Y
NOC1 = ttnn.NOC.RISCV_1_default  # routes -Y, then -X


@dataclass(frozen=True)
class Plan:
    G: int
    Mt: int
    Kt: int
    Nt: int
    Bw: int  # block width (tiles) a chip owns
    half_w: int  # East half width
    rh: int  # output rows per core
    cw: int  # col-pair width
    C: int  # matmul grid columns
    R: int  # matmul grid rows
    Q: int  # col-pairs per ring step
    n_items: int  # col-pairs over all steps
    kb: int
    num_kb: int
    w_depth: int
    out_slots: int
    L: int  # links per direction
    R_l: int  # grid rows per link
    n_land: int  # max arrivals per matmul core
    w_rot: int  # West half: col-pair position c computes the half's col-pair (c + w_rot) mod (half_w / cw)
    port_cores: tuple  # ((d, l) -> logical CoreCoord) as a tuple of ((d, l), (x, y))

    @property
    def item_tiles(self):
        return self.rh * self.cw

    def port(self, d, l):
        return dict(self.port_cores)[(d, l)]


# Chunks (perf rounds 1-2): A and EVERY W round land in chunks of CHUNK_K K tiles, each chunk's DRAM reads under its own
# transaction id and multicast as soon as they land, so compute starts on the first chunk and a round's multicast
# overlaps its own reads. A sender keeps chunks of DRAM reads issued ahead ACROSS rounds (the next round's sender, a
# different core, reads while the current round is still multicast): W_LEAD_ROUNDS rounds in steady state, ramping
# up from START_LEAD chunks at start-up (one more chunk every W_RAMP chunk steps) where A loads too (writer / reader
# heads). Measured (perf round 2, glm53_o_proj): fastest chip 132.0 -> 127.4 us; leads of 3-8 chunks, chunks of
# 8-16 K and w_depth 3-4 all within 0.7 us; whole-round chunks (no overlap of a round's reads and multicast) +4.5 us.
CHUNK_K = 16
START_LEAD = 3
W_LEAD_ROUNDS = 1
W_RAMP = 1


def chunk_params(plan):
    """(kc, w_lead, w_lead0): the chunk (largest divisor of kb up to CHUNK_K), the W sender's steady lead in chunks
    (a chunk ahead needs a free cb_w_block slot to land in, so at most w_depth rounds) and its start-up lead."""
    kc = min(CHUNK_K, plan.kb)
    while plan.kb % kc:
        kc //= 2
    cpr = plan.kb // kc
    w_lead = min(W_LEAD_ROUNDS * cpr, plan.w_depth * cpr)
    return kc, w_lead, max(1, min(START_LEAD, w_lead))


def west_rotation(half_w, cw, dram_banks):
    """Col-pair rotation of the West half (perf round 2): spreads the W columns read at the same time over the DRAM
    banks. W is interleaved by tile, so with Nt % dram_banks == 0 every page of output column n sits in bank
    n % dram_banks: a col-pair reads all its K from two banks. The 11 grid columns work on consecutive items, which
    alternate East / West with the same c; unrotated, an East and a West col-pair with the same c hit the same bank pair
    (up to 4 of 11 columns on one pair). Shifting West by half the bank-pair cycle puts them on different pairs (at
    most 3). Measured on glm53_o_proj: fastest chip 136.9 -> 131.9 us. For other Nt a column's pages rotate over
    the banks with k and the rotation is only a permutation of the half's col-pairs."""
    n_cp = half_w // cw
    return (dram_banks // (2 * cw)) % n_cp if n_cp else 0


def make_plan(grid, Mt, Kt, Nt, G, L, *, kb=64, w_depth=3, out_slots=2, cw=2, dram_banks=8):
    """The split for one shape on one worker grid. Raises ValueError when the shape does not fit the scheme."""
    R = grid.y
    C = min(grid.x - 1, MAX_MATMUL_CORES // R)
    if Nt % G:
        raise ValueError(f"matmul_reduce_scatter: N/32={Nt} does not split into {G} tile blocks")
    Bw = Nt // G
    if Bw % (2 * cw):
        raise ValueError(f"matmul_reduce_scatter: block width {Bw} tiles is not two halves of whole col-pairs")
    half_w = Bw // 2
    if Mt % R:
        raise ValueError(f"matmul_reduce_scatter: M/32={Mt} does not split over {R} grid rows")
    rh = Mt // R
    if rh * cw > 4:
        raise ValueError(f"matmul_reduce_scatter: {rh}x{cw} output tiles per core exceed fp32 DEST (4 tiles)")
    if R % L:
        raise ValueError(f"matmul_reduce_scatter: {R} grid rows do not split over {L} links")
    if grid.x - C < 1 or grid.y < 2 * L:
        raise ValueError("matmul_reduce_scatter: no room for the port cores beside the matmul grid")
    while Kt % kb:
        kb //= 2
    Q = 2 * half_w // cw
    n_items = G * Q
    if C > Q:
        raise ValueError("matmul_reduce_scatter: more grid columns than col-pairs per step")
    n_land = max(len([i for i in range(g, n_items, C) if i >= Q]) for g in range(C))
    ports = []
    for d in range(2):
        for l in range(L):
            ports.append(((d, l), (C, d * L + l)))  # column C, rows 0 .. 2L-1
    return Plan(
        G=G, Mt=Mt, Kt=Kt, Nt=Nt, Bw=Bw, half_w=half_w, rh=rh, cw=cw, C=C, R=R, Q=Q, n_items=n_items, kb=kb,
        num_kb=Kt // kb, w_depth=w_depth, out_slots=out_slots, L=L, R_l=R // L, n_land=n_land,
        w_rot=west_rotation(half_w, cw, dram_banks), port_cores=tuple(ports),
    )


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def matmul_core_range(plan):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(plan.C - 1, plan.R - 1))])


def port_core_list(plan):
    return [ttnn.CoreCoord(*xy) for _, xy in plan.port_cores]


def create_mesh_program_descriptor(
    mesh_device, a, w, out, landing, staging, sems, chips, plan, compute_config
):
    """chips: {mesh coord: {"s": ring position, "peer": {d: peer coord}, "links": {d: [link ids]}}}.
    sems: global semaphore addresses (arrival East, arrival West, ready)."""
    p = plan
    arr_e, arr_w, ready_addr = sems
    virt = mesh_device.worker_core_from_logical_core
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    mm_range = matmul_core_range(p)
    port_list = port_core_list(p)
    port_range = _crs(port_list)
    a_tile = int(a.buffer_aligned_page_size())
    w_tile = int(w.buffer_aligned_page_size())
    o_tile = int(out.buffer_aligned_page_size())
    item_bytes = p.item_tiles * o_tile
    xs = [virt(ttnn.CoreCoord(g, 0)).x for g in range(p.C)]
    ys = [virt(ttnn.CoreCoord(0, r)).y for r in range(p.R)]
    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    o_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    a_addr, w_addr, o_addr = int(a.buffer_address()), int(w.buffer_address()), int(out.buffer_address())
    landing_addr, staging_addr = int(landing.buffer_address()), int(staging.buffer_address())

    # per-stage DeviceZoneScopedN markers in every kernel, for a breakdown run only (see the kernels' heads)
    zones = [("MRS_STAGE_ZONES", "1")] if os.environ.get("TT_MRS_STAGE_ZONES") == "1" else []
    # ablation runs only (/perf-measure): TT_MRS_ABLATE=MM,WDRAM,... stubs those payloads, keeping every handshake
    zones += [(f"MRS_ABL_{x.strip()}", "1") for x in os.environ.get("TT_MRS_ABLATE", "").split(",") if x.strip()]

    mesh_desc = ttnn.MeshProgramDescriptor()
    for coord, ch in chips.items():
        s = ch["s"]
        program = ttnn.ProgramDescriptor()
        program.cbs = [
            ttnn.CBDescriptor(
                total_size=p.num_kb * p.rh * p.kb * a_tile,
                core_ranges=mm_range,
                format_descriptors=[ttnn.CBFormatDescriptor(CB_A_RESIDENT, a.dtype, a_tile)],
            ),
            ttnn.CBDescriptor(
                total_size=p.w_depth * p.kb * p.cw * w_tile,
                core_ranges=mm_range,
                format_descriptors=[ttnn.CBFormatDescriptor(CB_W_BLOCK, w.dtype, w_tile)],
            ),
            ttnn.cb_descriptor_from_sharded_tensor(CB_ARRIVAL, landing),
            ttnn.cb_descriptor_from_sharded_tensor(CB_PARTIAL_OUT, staging),
            ttnn.CBDescriptor(
                total_size=2 * p.R_l * item_bytes,
                core_ranges=port_range,
                format_descriptors=[ttnn.CBFormatDescriptor(CB_PORT_ITEMS, ttnn.bfloat16, o_tile)],
            ),
        ]
        program.semaphores = [
            ttnn.SemaphoreDescriptor(id=SEM_CONSUMED, core_type=ttnn.CoreType.WORKER, core_ranges=mm_range, initial_value=0),
            ttnn.SemaphoreDescriptor(id=SEM_GROUP_DONE, core_type=ttnn.CoreType.WORKER, core_ranges=mm_range, initial_value=0),
            ttnn.SemaphoreDescriptor(id=SEM_POLL, core_type=ttnn.CoreType.WORKER, core_ranges=mm_range, initial_value=0),
        ] + [
            ttnn.SemaphoreDescriptor(
                id=SEM_PORT_COL0 + g, core_type=ttnn.CoreType.WORKER, core_ranges=port_range, initial_value=0
            )
            for g in range(p.C)
        ]

        # ---- matmul cores ----
        kc, w_lead, w_lead0 = chunk_params(p)
        rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for g in range(p.C):
            for r in range(p.R):
                l = r // p.R_l
                lead_r = l * p.R_l + p.R_l - 1
                pe = virt(ttnn.CoreCoord(*p.port(0, l)))
                pw = virt(ttnn.CoreCoord(*p.port(1, l)))
                rd_rt[g][r] = [w_addr, s, g]
                wr_rt[g][r] = [
                    a_addr, o_addr, g, r, pe.x, pe.y, pw.x, pw.y, xs[g], ys[lead_r], int(r == lead_r), p.R_l - 1,
                    arr_e, arr_w,
                ]
                cp_rt[g][r] = [g]
        reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp"),
            core_ranges=mm_range,
            compile_time_args=[CB_W_BLOCK, p.kb, p.num_kb, p.Nt, p.cw, p.C, p.Q, p.n_items, p.G, p.Bw, p.half_w, w_tile]
            + [kc, w_lead, w_lead0, p.w_rot, W_RAMP]
            + w_ct,
            defines=zones,
            runtime_args=rd_rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=NOC0),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp"),
            core_ranges=mm_range,
            compile_time_args=[
                CB_A_RESIDENT, CB_ARRIVAL, CB_PARTIAL_OUT, p.kb, p.num_kb, p.Kt, p.rh, p.cw, p.C, p.Q, p.n_items, p.G,
                p.Bw, p.half_w, a_tile, o_tile, SEM_CONSUMED, SEM_GROUP_DONE, SEM_POLL, SEM_PORT_COL0, kc, START_LEAD,
                p.w_rot,
            ]
            + a_ct
            + o_ct,
            defines=zones,
            runtime_args=wr_rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=NOC1),
        )
        compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp"),
            core_ranges=mm_range,
            compile_time_args=[
                CB_A_RESIDENT, CB_W_BLOCK, CB_ARRIVAL, CB_PARTIAL_OUT, p.kb, p.num_kb, p.rh, p.cw, p.C, p.Q, p.n_items,
                kc,
            ],
            defines=zones,
            runtime_args=cp_rt,
            config=compute_config,
        )
        # W down each grid column, A along each grid row: every core of the group takes its turn as the sender.
        w_mcast = ttnn.Mcast(
            mesh_device,
            ttnn.McastConfig(noc=ttnn.NOC.NOC_0),
            mm_range,
            p.R,
            ttnn.McastRotatingSenderConfig(),
            ttnn.McastCoreOrder.ColumnMajor,
        )
        w_mcast.attach(program, "w", [reader], SEM_MCAST_FIRST)
        a_mcast = ttnn.Mcast(
            mesh_device,
            ttnn.McastConfig(noc=ttnn.NOC.NOC_1),
            mm_range,
            p.C,
            ttnn.McastRotatingSenderConfig(),
            ttnn.McastCoreOrder.RowMajor,
        )
        a_mcast.attach(program, "a", [writer], w_mcast.next_semaphore_id())

        # ---- port cores ----
        pr_rt, ps_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for (d, l), xy in p.port_cores:
            core = ttnn.CoreCoord(*xy)
            rows = list(range(l * p.R_l, (l + 1) * p.R_l))
            pr_rt[core.x][core.y] = [d, staging_addr] + xs + [ys[r] for r in rows]
            peer = ch["peer"][d]
            pn = node(peer)
            back = virt(ttnn.CoreCoord(*p.port(1 - d, l)))  # the peer's port that sends into this chip
            args = [d, landing_addr, arr_e if d == 0 else arr_w, ready_addr, back.x, back.y]
            args += [int(pn.mesh_id), int(pn.chip_id)] + xs + [ys[r] for r in rows]
            args += list(ttnn.setup_fabric_connection(mesh_device, node(coord), pn, ch["links"][d][l], program, core))
            ps_rt[core.x][core.y] = args
        port_ct = [CB_PORT_ITEMS, p.item_tiles, o_tile, p.C, p.Q, p.G, p.R_l]
        port_reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_port_reader.cpp"),
            core_ranges=port_range,
            compile_time_args=port_ct + [p.out_slots, SEM_PORT_COL0, SEM_CONSUMED],
            defines=zones,
            runtime_args=pr_rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=NOC0),
        )
        port_sender = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_port_sender.cpp"),
            core_ranges=port_range,
            compile_time_args=port_ct,
            defines=zones,
            runtime_args=ps_rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=NOC1),
        )
        program.kernels = [reader, writer, compute, port_reader, port_sender]
        r0, c0 = coord
        mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r0, c0), ttnn.MeshCoordinate(r0, c0))] = program
    return mesh_desc
