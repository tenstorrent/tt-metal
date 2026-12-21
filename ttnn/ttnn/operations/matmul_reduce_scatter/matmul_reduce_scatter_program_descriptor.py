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

Balanced split (Perf 1, perf_experiments/balance_split): the E = n_items % C leftover col-pairs (the last ones, on
grid columns 0 .. E-1) are K-split into nch pieces of kq K-tiles. Pieces 0 .. nch-2 run on lighter columns, each
inserted between two of that column's items, chained through an fp32 partial in L1 (pack fp32 -> NoC write into the
next piece core's cb_chain_in -> copy_tile (UnpackToDestFp32, exact) into DEST); the last piece runs on the leftover
column at the item's own place: DEST = chain partial (fp32), += the arrival (ELWADD into DEST, fp32), += its K-piece
of A x W, pack bf16 -> DRAM, exactly where the whole item ran before. The arrival lands where it always did and the
staging order is unchanged, so the ports are untouched. Busiest column: floor(n_items / C) + 1/nch items.
A column's work is a list of units (runtime args): a whole col-pair, or one K-piece of a leftover col-pair.
"""

from __future__ import annotations

import math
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
CB_PORT_ITEMS = 4  # port cores: port_depth col-pair group slots the matmul cores write their items into
CB_CHAIN_IN = 5  # fp32 partial of a K-split leftover col-pair, written here by the previous piece core (UnpackToDestFp32)
CB_CHAIN_OUT = 6  # fp32 partial this core packs for the next piece core
CB_ZERO = 7  # one bf16 zero tile: the second ELWADD operand of the arrival add at LoFi (filled only then)
CB_IDENT = 8  # one bfp8_b 32x32 identity tile: in0 of compute's arrival term DEST += I x arrival (Perf 2, dest_seed)

# Program semaphores. Matmul cores: 0..2 here, the two Mcast channels from 3. Port cores: one counter per grid
# column from 0, then `sent` and `base` (port_sems); ids are per core, so the two sets do not collide. The fabric
# connection takes the next free ones.
SEM_CHAIN = 0  # the previous piece core's fp32 partial landed in this core's cb_chain_in
SEM_GROUP_DONE = 1
SEM_POLL = 2
SEM_MCAST_FIRST = 3
SEM_PORT_COL0 = 0

MAX_MATMUL_CORES = 110  # Blackhole di/dt limit for matmul work

# Feed chunks (perf_experiments/startup_feed): the A and W feeds travel in chunks of FEED_KC K-tiles (a divisor of
# kb); a sender keeps FEED_AHEAD chunks of DRAM reads in flight (transaction ids) and multicasts each chunk as soon as
# it lands; compute waits per chunk. The core that sends the next round pre-issues that round's reads while it still
# receives the current one: W from chunk FEED_WLA_J of a round (from the last chunk while the current round is round
# 0: start-up priority), A before the last chunk of A round 0. Measured on deepseek_v3_o_proj, fastest chip (whole
# rounds, no look-ahead: 159.4 us): kc 16 153.9; kc 32 159.4 (156.9 without the look-ahead); kc 8 170.5; kc 16 with
# the round-0 look-ahead from chunk 1: 155.4; the look-ahead issuing all 4 chunks of the next round: 164.7.
FEED_KC = int(os.environ.get("TT_MRS_SF_KC", "16"))
FEED_AHEAD = int(os.environ.get("TT_MRS_SF_AHEAD", "2"))
FEED_WLA_J = int(os.environ.get("TT_MRS_SF_WLA_J", "1"))


NOC0 = ttnn.NOC.RISCV_0_default  # routes +X, then +Y
NOC1 = ttnn.NOC.RISCV_1_default  # routes -Y, then -X


# Work unit of a grid column (one uint32 runtime arg): col-pair i, K-piece q (UNIT_WHOLE = the whole K), flags.
UNIT_WHOLE = 0xFF
UNIT_CHAIN_IN = 1 << 24  # starts DEST from the fp32 partial in cb_chain_in
UNIT_CHAIN_OUT = 1 << 25  # packs fp32 into cb_chain_out; the writer sends it to the next piece core
UNIT_FINAL = 1 << 26  # the col-pair's last piece: adds the arrival, packs bf16 to the staging buffer like an item

# K-pieces per leftover col-pair (1 = whole items only). Measured on deepseek_v3_o_proj (perf_experiments/
# balance_split, fastest chip): 1 159.5 us, 2 158.4, 4 153.1 (busiest column 11 -> 10.25 items).
BALANCE_NCH = int(os.environ.get("TT_MRS_NCH", "4"))


def encode_unit(i, q, flags):
    return i | (q << 16) | flags


def balance_schedule(C, n_items, Kt, kb, nch):
    """Per grid column: its work units in order ((i, q, flags) tuples) and the grid column its piece's fp32 partial
    goes to (-1 = none). Returns (units, chain_next, kq, kr): kq K tiles per piece, streamed in W rounds of kr."""
    base, E = divmod(n_items, C)
    units = [[(i, UNIT_WHOLE, 0) for i in range(g, n_items, C)] for g in range(C)]
    nxt = [-1] * C
    if nch <= 1 or E == 0:
        return units, nxt, Kt, kb
    H = nch - 1  # helper pieces per leftover col-pair
    if Kt % nch:
        raise ValueError(f"matmul_reduce_scatter: Kt={Kt} does not split into {nch} K-pieces")
    kq = Kt // nch
    kr = min(kb, kq)
    if kb % kr or kq % kr:
        raise ValueError(f"matmul_reduce_scatter: K-piece {kq} and K-block {kb} do not share a round size")
    if E * H > C - E:
        raise ValueError(f"matmul_reduce_scatter: {E} leftover col-pairs x {H} helpers exceed the {C - E} lighter columns")
    if base <= H:
        raise ValueError("matmul_reduce_scatter: too few items per column to stagger the piece chain")
    # Piece p of every leftover col-pair is inserted before normal item base - H + p of its column: strictly later
    # positions along the chain, so the chain partial is ready an item early. The inserted piece delays the column's
    # later items, so each piece goes to the free light column whose delayed item comes latest in transport order
    # (the highest column index): late items are own-block (DRAM) items, not relays a downstream chip waits for.
    free = list(range(E, C))
    chains = [[None] * H + [e] for e in range(E)]
    for p in range(H):
        for e in range(E):
            chains[e][p] = free.pop()  # highest free column
    for e in range(E):
        i_e = base * C + e  # leftover col-pair e, the last item of grid column e
        chain = chains[e]
        units[e][-1] = (i_e, H, UNIT_FINAL | UNIT_CHAIN_IN)
        for p in range(H):
            h = chain[p]
            units[h].insert(base - H + p, (i_e, p, UNIT_CHAIN_OUT | (UNIT_CHAIN_IN if p else 0)))
            nxt[h] = chain[p + 1]
    return units, nxt, kq, kr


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
    port_cores: tuple  # ((d, l) -> logical CoreCoord) as a tuple of ((d, l), (x, y))
    port_depth: int  # col-pair groups a port buffers (cb_port_items slots)
    nch: int = 1  # K-pieces per leftover col-pair (1 = whole items only)
    kq: int = 0  # K tiles per piece
    kr: int = 0  # K tiles per piece round (a piece round fills kr x cw tiles of a cb_w_block slot)
    units: tuple = ()  # per grid column: tuple of (i, q, flags)
    chain_next: tuple = ()  # per grid column: next piece core's grid column, or -1

    @property
    def item_tiles(self):
        return self.rh * self.cw

    def port(self, d, l):
        return dict(self.port_cores)[(d, l)]


def make_plan(grid, Mt, Kt, Nt, G, L, *, kb=64, w_depth=3, out_slots=2, cw=2, port_depth=8, nch=BALANCE_NCH):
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
    # Slot credit vs the ports' per-column counters (a sum over the column's rows): a row may push its next item to a
    # port only after the port has sent the column's previous group there, so no counter ever counts one row twice.
    # That holds while port_depth <= the smallest gap (in port groups, group = col-pair // 2) between consecutive
    # col-pairs of one grid column at one port: C groups for the round-robin map with C odd (C / 2 with C even).
    gap = min((
        (b // 2 - a // 2)
        for g in range(C)
        for d in range(2)
        for a, b in zip(*(lambda xs: (xs, xs[1:]))([i for i in range(g, (G - 1) * Q, C) if i % 2 == d]))
    ), default=port_depth)
    port_depth = max(1, min(port_depth, gap))
    units, chain_next, kq, kr = balance_schedule(C, n_items, Kt, kb, nch)
    ports = []
    for d in range(2):
        for l in range(L):
            ports.append(((d, l), (C, d * L + l)))  # column C, rows 0 .. 2L-1
    return Plan(
        G=G, Mt=Mt, Kt=Kt, Nt=Nt, Bw=Bw, half_w=half_w, rh=rh, cw=cw, C=C, R=R, Q=Q, n_items=n_items, kb=kb,
        num_kb=Kt // kb, w_depth=w_depth, out_slots=out_slots, L=L, R_l=R // L, n_land=n_land, port_cores=tuple(ports),
        port_depth=port_depth, nch=nch, kq=kq, kr=kr, units=tuple(tuple(u) for u in units),
        chain_next=tuple(chain_next),
    )


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def matmul_core_range(plan):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(plan.C - 1, plan.R - 1))])


def port_core_list(plan):
    return [ttnn.CoreCoord(*xy) for _, xy in plan.port_cores]


def chain_compute_config(cfg, plan):
    """The caller's compute config (fidelity / fp32 DEST unchanged) with cb_chain_in unpacked straight to DEST in
    fp32, so a chain partial reloads exactly."""
    if plan.nch <= 1:
        return cfg
    out = ttnn.ComputeConfigDescriptor(
        math_fidelity=cfg.math_fidelity, fp32_dest_acc_en=cfg.fp32_dest_acc_en, math_approx_mode=cfg.math_approx_mode
    )
    out.dst_full_sync_en = cfg.dst_full_sync_en
    out.bfp8_pack_precise = cfg.bfp8_pack_precise
    modes = list(cfg.unpack_to_dest_mode) or [ttnn.UnpackToDestMode.Default] * 64
    modes[CB_CHAIN_IN] = ttnn.UnpackToDestMode.UnpackToDestFp32
    out.unpack_to_dest_mode = modes
    return out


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
    f32_tile = 32 * 32 * 4
    item_bytes = p.item_tiles * o_tile
    xs = [virt(ttnn.CoreCoord(g, 0)).x for g in range(p.C)]
    ys = [virt(ttnn.CoreCoord(0, r)).y for r in range(p.R)]
    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    o_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    a_addr, w_addr, o_addr = int(a.buffer_address()), int(w.buffer_address()), int(out.buffer_address())
    landing_addr, staging_addr = int(landing.buffer_address()), int(staging.buffer_address())

    kc = math.gcd(FEED_KC, p.kb, p.kr)  # feed chunk: divides the K-block and the piece round (16 for kb 64, kr 32)
    nsub = p.kb // kc  # feed chunks per K-round
    # per-stage DeviceZoneScopedN markers in every kernel, for a breakdown run only (see the kernels' heads)
    zones = [("MRS_STAGE_ZONES", "1")] if os.environ.get("TT_MRS_STAGE_ZONES") == "1" else []
    # perf ablation (breakdown runs only, wrong output by design): TT_MRS_ABLATE=mm,wread,wmcast,aread,amcast,xchg,out
    zones += [(f"MRS_ABL_{x.strip().upper()}", "1") for x in os.environ.get("TT_MRS_ABLATE", "").split(",") if x.strip()]
    # port semaphores after the column counters: groups sent (the matmul cores' slot credit) and the slots' address
    sem_port_sent = SEM_PORT_COL0 + p.C
    sem_port_base = sem_port_sent + 1
    push_defines = [
        ("MRS_PORT_DEPTH", str(p.port_depth)), ("MRS_R_L", str(p.R_l)),
        ("MRS_SEM_PORT_SENT", str(sem_port_sent)), ("MRS_SEM_PORT_BASE", str(sem_port_base)),
    ]
    max_payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
    # compute adds arrivals with ELWADD against a zero tile at LoFi (the identity term would truncate them there)
    lofi_defines = [("MRS_LOFI", "1")] if compute_config.math_fidelity == ttnn.MathFidelity.LoFi else []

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
                total_size=p.port_depth * p.R_l * item_bytes,
                core_ranges=port_range,
                format_descriptors=[ttnn.CBFormatDescriptor(CB_PORT_ITEMS, ttnn.bfloat16, o_tile)],
            ),
        ]
        program.cbs += [
            ttnn.CBDescriptor(
                total_size=o_tile,
                core_ranges=mm_range,
                format_descriptors=[ttnn.CBFormatDescriptor(CB_ZERO, ttnn.bfloat16, o_tile)],
            ),
            ttnn.CBDescriptor(
                total_size=a_tile,
                core_ranges=mm_range,
                format_descriptors=[ttnn.CBFormatDescriptor(CB_IDENT, a.dtype, a_tile)],
            ),
        ]
        if p.nch > 1:
            # one fp32 partial in, one out (a core runs at most one piece per call)
            program.cbs += [
                ttnn.CBDescriptor(
                    total_size=p.item_tiles * f32_tile,
                    core_ranges=mm_range,
                    format_descriptors=[ttnn.CBFormatDescriptor(CB_CHAIN_IN, ttnn.float32, f32_tile)],
                ),
                ttnn.CBDescriptor(
                    total_size=p.item_tiles * f32_tile,
                    core_ranges=mm_range,
                    format_descriptors=[ttnn.CBFormatDescriptor(CB_CHAIN_OUT, ttnn.float32, f32_tile)],
                ),
            ]
        program.semaphores = [
            ttnn.SemaphoreDescriptor(id=SEM_CHAIN, core_type=ttnn.CoreType.WORKER, core_ranges=mm_range, initial_value=0),
            ttnn.SemaphoreDescriptor(id=SEM_GROUP_DONE, core_type=ttnn.CoreType.WORKER, core_ranges=mm_range, initial_value=0),
            ttnn.SemaphoreDescriptor(id=SEM_POLL, core_type=ttnn.CoreType.WORKER, core_ranges=mm_range, initial_value=0),
        ] + [
            ttnn.SemaphoreDescriptor(
                id=SEM_PORT_COL0 + g, core_type=ttnn.CoreType.WORKER, core_ranges=port_range, initial_value=0
            )
            for g in range(p.C)
        ] + [
            ttnn.SemaphoreDescriptor(id=sid, core_type=ttnn.CoreType.WORKER, core_ranges=port_range, initial_value=0)
            for sid in (sem_port_sent, sem_port_base)
        ]

        # ---- matmul cores ----
        rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for g in range(p.C):
            for r in range(p.R):
                l = r // p.R_l
                lead_r = l * p.R_l + p.R_l - 1
                pe = virt(ttnn.CoreCoord(*p.port(0, l)))
                pw = virt(ttnn.CoreCoord(*p.port(1, l)))
                units = [encode_unit(*u) for u in p.units[g]]
                nxt = p.chain_next[g] if p.chain_next else -1
                rd_rt[g][r] = [w_addr, s, g, len(units)] + units
                wr_rt[g][r] = [
                    a_addr, o_addr, g, r, pe.x, pe.y, pw.x, pw.y, xs[g], ys[lead_r], int(r == lead_r), p.R_l - 1,
                    arr_e, arr_w, xs[nxt] if nxt >= 0 else 0, ys[r], len(units),
                ] + units
                cp_rt[g][r] = [g, len(units)] + units
        reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp"),
            core_ranges=mm_range,
            compile_time_args=[CB_W_BLOCK, p.kb, p.num_kb, p.Nt, p.cw, p.C, p.Q, p.n_items, p.G, p.Bw, p.half_w, w_tile]
            + [kc, FEED_AHEAD, min(FEED_WLA_J, nsub - 1), nsub - 1, p.w_depth, p.kq, p.kr]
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
                p.Bw, p.half_w, a_tile, o_tile, SEM_CHAIN, SEM_GROUP_DONE, SEM_POLL, SEM_PORT_COL0,
            ]
            + [kc, FEED_AHEAD, nsub - 1, CB_CHAIN_IN, CB_CHAIN_OUT, CB_ZERO, f32_tile, CB_IDENT]
            + a_ct
            + o_ct,
            defines=zones + push_defines + lofi_defines,
            runtime_args=wr_rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=NOC1),
        )
        compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp"),
            core_ranges=mm_range,
            compile_time_args=[
                CB_A_RESIDENT, CB_W_BLOCK, CB_ARRIVAL, CB_PARTIAL_OUT, p.kb, p.num_kb, p.rh, p.cw, p.C, p.Q, p.n_items,
                kc, CB_CHAIN_IN, CB_CHAIN_OUT, CB_ZERO, p.kq, p.kr, CB_IDENT,
            ],
            defines=zones,
            runtime_args=cp_rt,
            config=chain_compute_config(compute_config, p),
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

        # ---- port cores (sender only: the matmul cores push their items into the port's slots) ----
        ps_rt = ttnn.RuntimeArgs()
        for (d, l), xy in p.port_cores:
            core = ttnn.CoreCoord(*xy)
            rows = list(range(l * p.R_l, (l + 1) * p.R_l))
            peer = ch["peer"][d]
            pn = node(peer)
            back = virt(ttnn.CoreCoord(*p.port(1 - d, l)))  # the peer's port that sends into this chip
            args = [d, landing_addr, arr_e if d == 0 else arr_w, ready_addr, back.x, back.y]
            args += [int(pn.mesh_id), int(pn.chip_id)] + xs + [ys[r] for r in rows]
            args += list(ttnn.setup_fabric_connection(mesh_device, node(coord), pn, ch["links"][d][l], program, core))
            ps_rt[core.x][core.y] = args
        port_ct = [CB_PORT_ITEMS, p.item_tiles, o_tile, p.C, p.Q, p.G, p.R_l]
        port_sender = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_port_sender.cpp"),
            core_ranges=port_range,
            compile_time_args=port_ct + [p.port_depth, SEM_PORT_COL0, sem_port_sent, sem_port_base, max_payload],
            defines=zones,
            runtime_args=ps_rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=NOC1),
        )
        program.kernels = [reader, writer, compute, port_sender]
        r0, c0 = coord
        mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r0, c0), ttnn.MeshCoordinate(r0, c0))] = program
    return mesh_desc
