# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — host plan and MeshProgramDescriptor (one generic_op dispatch per call).

Per chip p of a ring of G chips (cluster_axis), with A_p (M, K) and W_p (K, N):

  * Matmul cores: a rows x cols rectangle of the worker grid (rows = M bands, cols <= 110 / rows). Core (c, r) owns
    output rows [r*block_m, (r+1)*block_m) and, inside every column stripe of S = Nt / G tiles, the columns
    [half_off + n_off(c), + block_n(c)); columns 0..cols0-1 are half 0 of every stripe, the rest half 1.
    A is read once (column-0 cores, row multicast) and stays resident; W streams per K-block (row-0 cores, column
    multicast). Each core walks G slots, one stripe piece per slot, in ring transport order (`_pieces`), and its
    finished piece (an *item*, block_m x block_n bf16 tiles) is pulled by a port and sent to the same core of a
    neighbour chip, or (own stripe) written to the output.
  * Port cores (one per direction and link, column `cols`): the puller (NCRISC) waits for an entry's flag (the source
    writes the entry's L1 address into it), reads it over the NoC and frees the source; the sender (BRISC) writes the
    port's entries over the fabric into the destination cores' recv L1 tensors as one stream of full packets.
    Perf 2 (row_handoff): one entry per TILE-ROW of an item (slot-major, then tile-row, then cores row-major), handed
    off as soon as the compute has combined that row (before the next row's last DEST window); arrivals are counted
    per stream (one counter per (neighbour, link) on the receiving chip's peer port core, incremented by every packet
    with the entries it completed), so packets stay full across row boundaries.
  * Arrivals are added in fp32 DEST by the destination's compute, per tile-row (relay pieces: + one arrival; own:
    + two).
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
NOC0 = ttnn.NOC.RISCV_0_default  # routes +X, then +Y
NOC1 = ttnn.NOC.RISCV_1_default  # routes -Y, then -X

# CB indices (semantic names in the kernels).
CB_ACT, CB_WGT, CB_ITEM, CB_SUM, CB_SUM2, CB_RECV = 0, 1, 2, 3, 4, 5
CB_STAGE = 0  # port cores
# cb_stage is a byte ring of STAGE_PACKETS full fabric packets: the puller packs items back to back, the sender cuts
# the stream into full packets (fused scatter writes across item boundaries) (Perf 1: transport alone 103.9 -> 85.2 us)
STAGE_PACKETS = 6
WGT_DEPTH_MIN = 3  # W K-blocks in cb_wgt at least: block g multicast while g+1 is read, compute on g-1
# K-blocks per DEST window at most: the compute holds each tile-row's fp32 subblock in DEST across this many kb-blocks
# and packs once per window (Perf 1: matmul alone 121.2 -> 102.2 us at kb 12). cb_wgt then holds 2 x window blocks
# (the window + the read / multicast pipeline); window 8 measured slower in the op (the W multicast falls behind).
DEST_WINDOW = 4
K_BLOCK = 12  # K tiles per W / A block (the planner takes the largest divisor of Kt <= this that fits L1)
# Slot 0's first K-block goes as this many units of kb / S0_SPLIT K-tiles (A, W fed and multicast unit by unit), so its
# compute starts on half a block (Perf 2, slot0_shape: first data at the compute 4.4 -> 2.8 us). Only where slot 0's
# compute is behind its feed (block_m >= 2: the compute kernel's slot-0 window ramp fills the feed waits with the later
# rows); with one tile-row the compute waits on the feed anyway and the extra unit only costs the W stream a multicast
# (M 320: +0.9 us). A K-block that does not split evenly goes whole.
S0_SPLIT = 2
PULL_BATCH = 2  # items per puller read barrier
FLAG_STRIDE = 16  # bytes between port flag words
MAX_MATMUL_CORES = 110  # di/dt limit for matmul work on Blackhole
L1_BUDGET = 1_461_120  # allocator L1 on a Blackhole worker
TILE = 32
ITEM_PAGE = TILE * TILE * 2  # bytes of a bf16 tile: items, arrivals (recv), staging and the output are bf16
ACC_PAGE = TILE * TILE * 4  # bytes of an fp32 tile: the matmul accumulator (fp32_dest_acc_en)

ROLE_START, ROLE_RELAY, ROLE_OWN = 0, 1, 2
def zone_defines():
    """MRS_ZONES=1: compile the kernels' stage zones (per-stage breakdown with the device profiler)."""
    out = [("MRS_ZONES", "1")] if os.environ.get("MRS_ZONES", "0") == "1" else []
    # perf-only ablations (wrong results by design): MRS_ABL=NAME[,NAME] -> -DMRS_ABL_NAME
    for name in filter(None, os.environ.get("MRS_ABL", "").split(",")):
        out.append((f"MRS_ABL_{name}", "1"))
    return out


def debug_partial():
    """MRS_DEBUG_PARTIAL=1: matmul only, every slot's item written to a (M, N) partial output, no fabric."""
    return os.environ.get("MRS_DEBUG_PARTIAL", "0") == "1"


# ---------------------------------------------------------------------------------------------------------------------
# Ring schedule
# ---------------------------------------------------------------------------------------------------------------------


def _pieces(G, half):
    """Slot order of one half's pieces: [(dir, d, role)], d = distance from this chip to the stripe's owner forward
    ((j - p) mod G), dir 'f' (sent to p+1) / 'b' (sent to p-1) / None (own).

    Each half-stripe is summed by two chains meeting at its owner j (fabric_reduce_scatter's balanced ring): half 0
    forward from j - G/2 (G/2 hops) and backward from j + G/2 - 1; half 1 forward from j - G/2 + 1 and backward from
    j + G/2. A chain's start is computed first, its relays in chain order, so a relay's arrival is always an earlier
    slot of its upstream neighbour. Half 0 sends its forward pieces first, half 1 its backward pieces first, so every
    slot loads both directions."""
    h = G // 2
    if half == 0:
        fwd = [("f", d, ROLE_START if d == h else ROLE_RELAY) for d in range(h, 0, -1)]
        bwd = [("b", d, ROLE_START if d == h + 1 else ROLE_RELAY) for d in range(h + 1, G)]
        seq = fwd + bwd
    else:
        bwd = [("b", d, ROLE_START if d == h else ROLE_RELAY) for d in range(h, G)]
        fwd = [("f", d, ROLE_START if d == h - 1 else ROLE_RELAY) for d in range(h - 1, 0, -1)]
        seq = bwd + fwd
    return seq + [(None, 0, ROLE_OWN)]


def _send_slots(seq):
    """Per direction, the slots in which a half sends (its k-th send in that direction is send_slots[dir][k - 1])."""
    return {d: [k for k, x in enumerate(seq) if x[0] == d] for d in ("f", "b")}


def _half_schedule(G, half):
    """Per slot of one half: dict(dir, d, role, send_slot (recv slot at the receiver), wait (counter, value) list,
    recv_tiles_items (arrival items pushed before the slot's combine)).

    Arrival counter A counts items from p-1 (its forward sends), B from p+1 (its backward sends), in the sender's slot
    order; recv slots are numbered in the receiver's consumption order: relay pieces, then own-forward, own-backward."""
    seq = _pieces(G, half)
    f_sends = [d for (dr, d, role) in seq if dr == "f"]
    b_sends = [d for (dr, d, role) in seq if dr == "b"]
    relays = [(dr, d) for (dr, d, role) in seq if role == ROLE_RELAY]
    n_relay = len(relays)

    def recv_slot(dr, d_recv):
        if d_recv == 0:
            return n_relay + (0 if dr == "f" else 1)
        return relays.index((dr, d_recv))

    out = []
    for dr, d, role in seq:
        e = dict(dir=dr, d=d, role=role, waits=[], arrivals=0, send_slot=None)
        if role != ROLE_OWN:
            # what I send: forward piece d lands as the receiver's piece d-1, backward piece d as d+1 (G = own)
            e["send_slot"] = recv_slot(dr, d - 1) if dr == "f" else recv_slot(dr, (d + 1) % G)
        if role == ROLE_RELAY:
            # my arrival: forward piece d came from p-1's piece d+1, backward piece d from p+1's piece d-1
            sender_d = d + 1 if dr == "f" else d - 1
            sends = f_sends if dr == "f" else b_sends
            e["waits"] = [("A" if dr == "f" else "B", sends.index(sender_d) + 1)]
            e["arrivals"] = 1
        elif role == ROLE_OWN:
            e["waits"] = [("A", f_sends.index(1) + 1), ("B", b_sends.index(G - 1) + 1)]
            e["arrivals"] = 2
        out.append(e)
    totals = {"A": len(f_sends), "B": len(b_sends)}  # arrivals expected per counter: as many as the sender sends
    return out, n_relay, totals


# ---------------------------------------------------------------------------------------------------------------------
# Plan (cached per mesh, shapes, links)
# ---------------------------------------------------------------------------------------------------------------------


def _split_even(total, parts):
    base, rem = divmod(total, parts)
    return [base + (1 if i < rem else 0) for i in range(parts)]


def _largest_divisor_at_most(n, cap):
    for d in range(min(n, cap), 0, -1):
        if n % d == 0:
            return d
    return 1


class Plan:
    """Everything about a call that does not depend on tensor addresses."""

    def __init__(self, mesh_device, a_shape, w_shape, *, cluster_axis, num_links, kb=None):
        self.mesh_shape = tuple(mesh_device.shape)
        G = self.mesh_shape[cluster_axis]
        if G < 4 or G % 2:
            raise ValueError(f"matmul_reduce_scatter: a ring of {G} chips is not an even ring of at least 4")
        self.G = G
        M, K = a_shape[-2], a_shape[-1]
        N = w_shape[-1]
        Mt, Kt, Nt = M // TILE, K // TILE, N // TILE
        self.Mt, self.Kt, self.Nt = Mt, Kt, Nt
        S = Nt // G
        if Nt % G or S < 2:
            raise ValueError(f"matmul_reduce_scatter: N = {N} does not split into {G} stripes of at least 2 tiles")
        self.S = S
        self.H = [S // 2, S - S // 2]  # half-stripe widths in tiles

        grid = mesh_device.compute_with_storage_grid_size()
        if grid.x < 3:
            raise ValueError("matmul_reduce_scatter: worker grid too narrow for a port column")
        rows = _largest_divisor_at_most(Mt, grid.y)
        cols = min(grid.x - 1, MAX_MATMUL_CORES // rows)
        # fewest columns whose busiest core is no wider than the full split's: frees columns for the ports, so each
        # port can sit in its own column beside its Ethernet core (Perf 1: all four in one column shared one NoC1
        # uplink and one NoC0 column; the matmul side costs ~1.7 us for the lost column, the transport gains more)
        busiest = lambda n: max(-(-self.H[0] // (n // 2)), -(-self.H[1] // (n - n // 2)))
        while cols - 1 >= 2 and busiest(cols - 1) == busiest(cols):
            cols -= 1
        self.rows, self.cols = rows, cols
        self.block_m = Mt // rows
        cols0 = cols // 2
        self.cols_half = [cols0, cols - cols0]
        widths = _split_even(self.H[0], cols0) + _split_even(self.H[1], cols - cols0)
        if min(widths) < 1:
            raise ValueError("matmul_reduce_scatter: more matmul columns than half-stripe tiles")
        self.widths = widths
        self.half_of = [0 if c < cols0 else 1 for c in range(cols)]
        n_off = []
        for c in range(cols):
            first = 0 if c < cols0 else cols0
            n_off.append(sum(widths[first:c]))
        self.n_off = n_off
        self.half_off = [0, self.H[0]]
        self.block_n_max = max(widths)
        if self.block_n_max > 8:
            raise ValueError("matmul_reduce_scatter: block_n above the fp32 full-sync DEST (8 tiles)")
        if self.block_n_max * ITEM_PAGE > ttnn.get_tt_fabric_max_payload_size_bytes():
            raise ValueError("matmul_reduce_scatter: a tile-row of an item exceeds the fabric packet payload")

        # K block: the largest divisor of Kt not above the knob whose L1 footprint fits
        self.kb, self.win = self._choose_kb(kb)
        self.num_kblocks = Kt // self.kb
        self.s0_split = S0_SPLIT if self.kb % S0_SPLIT == 0 and self.block_m >= 2 else 1
        self.wgt_depth = self.wgt_depth_for(self.win)

        self.num_links = num_links
        self.link_of_row = [r * num_links // rows for r in range(rows)]
        if 2 * num_links > grid.y:
            raise ValueError("matmul_reduce_scatter: too few rows for the port cores")
        # ports_by_chip[mesh coord][(dir, link)] -> logical core; x0 = first matmul column
        if os.environ.get("TT_METAL_EMULE_MODE"):
            # carve-out: the emulator runs no Ethernet cores (nothing to probe) and has no NoC timing: matmul at x 0,
            # ports stacked in the last column
            self.x0 = 0
            fixed = {}
            i = 0
            for dr in ("f", "b"):
                for l in range(num_links):
                    fixed[(dr, l)] = ttnn.CoreCoord(grid.x - 1, i)
                    i += 1
            self.ports_by_chip = {
                (r, c): dict(fixed) for r in range(self.mesh_shape[0]) for c in range(self.mesh_shape[1])
            }
            self.placement_report = None
        else:
            from . import matmul_reduce_scatter_placement as _pl

            self.x0, self.ports_by_chip, self.placement_report = _pl.place(
                mesh_device, cluster_axis=cluster_axis, num_links=num_links, grid=grid, rows=rows, cols=cols
            )
        port_cores = sorted({(c.x, c.y) for d in self.ports_by_chip.values() for c in d.values()})

        self.sched = []
        self.n_relay = []
        self.totals = []
        for half in (0, 1):
            s, nr, tot = _half_schedule(G, half)
            self.sched.append(s)
            self.n_relay.append(nr)
            self.totals.append(tot)
        self.recv_slots = max(self.n_relay) + 2
        self.recv_tiles = self.recv_slots * self.block_m * self.block_n_max

        # port entries (one per tile-row of an item) in send order: slot-major, then tile-row, then cores row-major,
        # so every core's row 0 of a slot goes before any row 1 (row 0 lands about half a DEST window earlier)
        self.entries = {(dr, l): [] for dr in ("f", "b") for l in range(num_links)}
        self.flag_index = {}  # (c, r, slot, tile-row) -> entry index on its port = its position in the stream
        for s in range(G - 1):
            for i in range(self.block_m):
                for r in range(rows):
                    for c in range(cols):
                        e = self.sched[self.half_of[c]][s]
                        key = (e["dir"], self.link_of_row[r])
                        self.flag_index[(c, r, s, i)] = len(self.entries[key])
                        self.entries[key].append((c, r, s, i))
        self.max_entries = max(len(v) for v in self.entries.values())

        x0 = self.x0
        self.matmul_crs = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(x0, 0), ttnn.CoreCoord(x0 + cols - 1, rows - 1))]
        )
        self.port_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y))
                                           for x, y in port_cores])
        # matmul columns are indexed c = 0..cols-1 everywhere below; logical x = x0 + c
        self.virt = {}
        for r in range(rows):
            for c in range(cols):
                self.virt[(c, r)] = mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x0 + c, r))
        self.port_virt = {
            coord: {key: mesh_device.worker_core_from_logical_core(core) for key, core in d.items()}
            for coord, d in self.ports_by_chip.items()
        }

    def _choose_kb(self, kb):
        # K_BLOCK (12): measured best of 8/12/16/24/32/48 on glm53_dense_ffn_down (Perf 1, harness fastest/slowest us:
        # 135.7/148.9, 134.0/146.7, 134.4/148.6, 138.4/151.2, 141.7/153.9, 149.5/161.0). Small W/A blocks start the
        # first slot sooner and pipeline the multicasts finer (data-movement overhead 18 -> 6 us) at the cost of more
        # fp32 L1-acc spills (+10 us of matmul alone); the earlier first items also shorten the transport tail.
        # Returns (kb, window): the largest kb <= the knob, then the largest DEST window <= DEST_WINDOW dividing the
        # slot's K-blocks, whose L1 footprint fits.
        target = kb or int(os.environ.get("MRS_KB", str(K_BLOCK)))  # MRS_KB: K-block knob override (experiments)
        for cand in range(min(target, self.Kt), 0, -1):
            if self.Kt % cand:
                continue
            nk = self.Kt // cand
            for win in range(min(DEST_WINDOW, nk), 0, -1):
                if nk % win == 0 and self.l1_bytes(cand, self.wgt_depth_for(win)) <= L1_BUDGET:
                    return cand, win
        raise ValueError("matmul_reduce_scatter: no K block fits L1 with A resident")

    @staticmethod
    def wgt_depth_for(win):
        return max(WGT_DEPTH_MIN, 2 * win)

    def l1_bytes(self, kb, wgt_depth):
        bn = self.block_n_max
        return (
            self.block_m * self.Kt * ITEM_PAGE  # cb_act (A resident, bf16)
            + wgt_depth * kb * bn * 1088  # cb_wgt (bf8_b): the DEST window + the read / multicast pipeline
            + 2 * self.block_m * bn * ACC_PAGE  # cb_sum + cb_sum2
            + 2 * self.block_m * bn * ITEM_PAGE  # cb_item
            + (self.G - 1) * self.block_m * bn * ITEM_PAGE  # cb_recv (relay pieces + own fwd / bwd = G - 1 items)
            + 4096
        )

    def cols_with_width(self, w):
        return [c for c in range(self.cols) if self.widths[c] == w]


# ---------------------------------------------------------------------------------------------------------------------
# Persistent device resources (cached per mesh and plan): counters, port flags, recv buffers
# ---------------------------------------------------------------------------------------------------------------------

_PLAN_CACHE, _RES_CACHE, _MCAST_CACHE = {}, {}, {}


def get_plan(mesh_device, a_shape, w_shape, *, cluster_axis, num_links, kb=None):
    key = (id(mesh_device), tuple(a_shape), tuple(w_shape), cluster_axis, num_links, kb)
    if key not in _PLAN_CACHE:
        _PLAN_CACHE[key] = (mesh_device, Plan(mesh_device, a_shape, w_shape, cluster_axis=cluster_axis,
                                              num_links=num_links, kb=kb))
    return _PLAN_CACHE[key][1]


def _l1_sharded(mesh_device, crs, n_cores, shard_shape, dtype, layout, torch_dtype):
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(crs, list(shard_shape), ttnn.ShardOrientation.ROW_MAJOR),
    )
    host = torch.zeros((n_cores * shard_shape[0], shard_shape[1]), dtype=torch_dtype)
    return ttnn.from_torch(host, dtype=dtype, layout=layout, device=mesh_device, memory_config=mem,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))


def get_resources(mesh_device, plan):
    key = (id(mesh_device), id(plan))
    if key not in _RES_CACHE:
        n_mm = plan.rows * plan.cols
        n_ports = plan.port_crs.num_cores()
        # Global semaphores: created with a blocking zero write, so every chip's counters are zero before any program
        # (and so any neighbour's increment) runs.
        sems = {
            "freed": ttnn.create_global_semaphore(mesh_device, plan.matmul_crs, 0),
            "ready": ttnn.create_global_semaphore(mesh_device, plan.port_crs, 0),
            # arrival stream counters (one per port: the stream its peer sends to this chip), monotonic over calls;
            # each matmul core's call count (the counters' per-call base) and the landing word of its stream polls
            "stream": ttnn.create_global_semaphore(mesh_device, plan.port_crs, 0),
            "calls": ttnn.create_global_semaphore(mesh_device, plan.matmul_crs, 0),
            "scratch": ttnn.create_global_semaphore(mesh_device, plan.matmul_crs, 0),
        }
        # recv: per matmul core recv_slots items of block_m x block_n_max bf16 tiles (one tile-row of tiles)
        recv = _l1_sharded(mesh_device, plan.matmul_crs, n_mm, (TILE, TILE * plan.recv_tiles), ttnn.bfloat16,
                           ttnn.TILE_LAYOUT, torch.bfloat16)
        # flags: per port one word every FLAG_STRIDE bytes per entry
        words = max(1, plan.max_entries) * FLAG_STRIDE // 4
        words = ((words + 255) // 256) * 256
        flags = _l1_sharded(mesh_device, plan.port_crs, n_ports, (1, words), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                            torch.int32)
        _RES_CACHE[key] = (mesh_device, sems, recv, flags)
    _, sems, recv, flags = _RES_CACHE[key]
    return {
        "sem": {k: int(ttnn.get_global_semaphore_address(v)) for k, v in sems.items()},
        "recv": recv,
        "recv_addr": int(recv.buffer_address()),
        "flags_addr": int(flags.buffer_address()),
    }


def _mcasts(mesh_device, plan):
    key = (id(mesh_device), id(plan))
    if key not in _MCAST_CACHE:
        # A: one group per grid row (row-major, `cols` cores), sender = column 0; fed by the writer RISC on NoC1
        mc_a = ttnn.Mcast(mesh_device, ttnn.McastConfig(noc=ttnn.NOC.NOC_1, handshake=True), plan.matmul_crs,
                          plan.cols, ttnn.McastFixedSenderConfig(), ttnn.McastCoreOrder.RowMajor)
        # W: one group per grid column (column-major, `rows` cores), sender = row 0; fed by the reader RISC on NoC0
        mc_w = ttnn.Mcast(mesh_device, ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=True), plan.matmul_crs,
                          plan.rows, ttnn.McastFixedSenderConfig(), ttnn.McastCoreOrder.ColumnMajor)
        _MCAST_CACHE[key] = (mesh_device, mc_a, mc_w)
    return _MCAST_CACHE[key][1:]


# ---------------------------------------------------------------------------------------------------------------------
# Program descriptor
# ---------------------------------------------------------------------------------------------------------------------


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _cb(index, total_size, cores, dtype, page):
    return ttnn.CBDescriptor(
        total_size=total_size,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
    )


def _dm(risc, noc):
    return ttnn.DataMovementConfigDescriptor(processor=getattr(ttnn.DataMovementProcessor, risc), noc=noc)


def create_mesh_program_descriptor(mesh_device, plan, res, a, w, out, *, cluster_axis, math_fidelity):
    DEBUG_PARTIAL = debug_partial()
    zones = zone_defines()
    G = plan.G
    rows, cols = plan.rows, plan.cols
    bm = plan.block_m
    act_page = int(a.buffer_aligned_page_size())
    wgt_page = int(w.buffer_aligned_page_size())
    out_page = int(out.buffer_aligned_page_size())
    a_addr, w_addr, out_addr = int(a.buffer_address()), int(w.buffer_address()), int(out.buffer_address())
    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    o_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    sem = res["sem"]
    recv_addr, flags_addr = res["recv_addr"], res["flags_addr"]
    mc_a, mc_w = _mcasts(mesh_device, plan)
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    widths = sorted(set(plan.widths), reverse=True)
    out_width_tiles = plan.S  # output tile columns per chip (scatter_dim=-1)

    mesh_desc = ttnn.MeshProgramDescriptor()
    R, C = plan.mesh_shape
    for mr in range(R):
        for mc in range(C):
            coord = (mr, mc)
            p = coord[cluster_axis]
            nxt = list(coord)
            prv = list(coord)
            nxt[cluster_axis] = (p + 1) % G
            prv[cluster_axis] = (p - 1) % G
            nxt, prv = tuple(nxt), tuple(prv)
            program = ttnn.ProgramDescriptor()

            # ---------------- CBs ----------------
            cbs = [_cb(CB_ACT, bm * plan.Kt * act_page, plan.matmul_crs, a.dtype, act_page)]
            group_crs = {}
            for wd in widths:
                cores = [ttnn.CoreCoord(plan.x0 + c, r) for c in plan.cols_with_width(wd) for r in range(rows)]
                gcrs = _crs(cores)
                group_crs[wd] = gcrs
                cbs += [
                    _cb(CB_WGT, plan.wgt_depth * plan.kb * wd * wgt_page, gcrs, w.dtype, wgt_page),
                    _cb(CB_ITEM, 2 * bm * wd * ITEM_PAGE, gcrs, ttnn.bfloat16, ITEM_PAGE),
                    _cb(CB_SUM, bm * wd * ACC_PAGE, gcrs, ttnn.float32, ACC_PAGE),
                    _cb(CB_SUM2, bm * wd * ACC_PAGE, gcrs, ttnn.float32, ACC_PAGE),
                ]
            cbs.append(ttnn.cb_descriptor_from_sharded_tensor(CB_RECV, res["recv"]))
            pkt_tiles = ttnn.get_tt_fabric_max_payload_size_bytes() // ITEM_PAGE
            ring_tiles = STAGE_PACKETS * pkt_tiles
            if ring_tiles < PULL_BATCH * plan.block_n_max + pkt_tiles:  # a pull batch = PULL_BATCH tile-rows
                raise ValueError("matmul_reduce_scatter: the port stage ring does not hold a pull batch and a packet")
            if not DEBUG_PARTIAL:
                cbs.append(_cb(CB_STAGE, ring_tiles * ITEM_PAGE, plan.port_crs, ttnn.bfloat16, ITEM_PAGE))
            program.cbs = cbs

            # ---------------- matmul-core kernels ----------------
            reader_kernels, writer_kernels, compute_kernels = [], [], []
            for wd in widths:
                gcrs = group_crs[wd]
                rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                for c in plan.cols_with_width(wd):
                    half = plan.half_of[c]
                    sched = plan.sched[half]
                    for r in range(rows):
                        m0 = r * bm
                        n_in_stripe = plan.half_off[half] + plan.n_off[c]
                        n_start = [((p + e["d"]) % G) * plan.S + n_in_stripe for e in sched]
                        X = plan.x0 + c
                        rd_rt[X][r] = [w_addr] + n_start
                        cp_rt[X][r] = [0 if DEBUG_PARTIAL else e["role"] for e in sched]
                        link = plan.link_of_row[r]
                        pa = plan.port_virt[coord][("b", link)]  # hosts the stream from p-1's forward port
                        pb = plan.port_virt[coord][("f", link)]  # hosts the stream from p+1's backward port
                        wargs = [out_addr, m0, n_in_stripe, sem["freed"], a_addr, pa.x, pa.y, pb.x, pb.y,
                                 sem["stream"], sem["calls"], sem["scratch"], len(plan.entries[("f", link)]),
                                 len(plan.entries[("b", link)])]
                        send_slots = _send_slots([(e["dir"],) for e in sched])
                        for s, e in enumerate(sched):
                            waits = dict(e["waits"])  # counter -> k: the k-th send of this core on the neighbour

                            def pos(ctr, d, i):
                                # stream position of tile-row i of that send: its entry index on the sender port + 1
                                if ctr not in waits:
                                    return 0
                                return plan.flag_index[(c, r, send_slots[d][waits[ctr] - 1], i)] + 1

                            was = [pos("A", "f", i) for i in range(bm)]
                            wbs = [pos("B", "b", i) for i in range(bm)]
                            if e["role"] == ROLE_OWN or DEBUG_PARTIAL:
                                px = py = 0
                                fas = [0] * bm
                            else:
                                pv = plan.port_virt[coord][(e["dir"], link)]
                                px, py = pv.x, pv.y
                                fas = [flags_addr + plan.flag_index[(c, r, s, i)] * FLAG_STRIDE for i in range(bm)]
                            role = ROLE_START if DEBUG_PARTIAL else e["role"]
                            # debug: every slot's item to the partial tensor at its absolute columns
                            dbg_n = n_start[s]
                            wargs += [role] + was + wbs + [px, py] + fas + [dbg_n]
                        wr_rt[X][r] = wargs
                rd_ct = [CB_WGT, plan.Kt, plan.kb, wd, plan.Nt, G, wgt_page, plan.wgt_depth, plan.s0_split] + w_ct
                reader_kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp"),
                        source_type=src,
                        core_ranges=gcrs,
                        compile_time_args=rd_ct,
                        defines=zones,
                        runtime_args=rd_rt,
                        config=_dm("RISCV_1", NOC0),
                    )
                )
                wr_ct = [CB_ITEM, CB_RECV, bm, wd, G, out_page, plan.Nt if DEBUG_PARTIAL else out_width_tiles,
                         CB_ACT, plan.Kt, plan.kb, act_page, plan.s0_split] + o_ct + a_ct
                writer_kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp"),
                        source_type=src,
                        core_ranges=gcrs,
                        compile_time_args=wr_ct,
                        defines=([("MRS_DEBUG_PARTIAL", "1")] if DEBUG_PARTIAL else []) + zones,
                        runtime_args=wr_rt,
                        config=_dm("RISCV_0", NOC1),
                    )
                )
                cp_ct = [CB_ACT, CB_WGT, CB_ITEM, CB_SUM, CB_SUM2, CB_RECV, bm, wd, plan.kb, plan.num_kblocks, G,
                         plan.win, plan.wgt_depth, plan.s0_split]
                compute_kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp"),
                        source_type=src,
                        core_ranges=gcrs,
                        compile_time_args=cp_ct,
                        defines=zones,
                        runtime_args=cp_rt,
                        config=ttnn.ComputeConfigDescriptor(
                            math_fidelity=math_fidelity,
                            fp32_dest_acc_en=True,
                            dst_full_sync_en=True,
                            math_approx_mode=False,
                        ),
                    )
                )
            mc_a.attach(program, "a", writer_kernels, 0)
            mc_w.attach(program, "w", reader_kernels, mc_a.next_semaphore_id())
            kernels = reader_kernels + writer_kernels + compute_kernels

            # ---------------- port kernels ----------------
            if not DEBUG_PARTIAL:
                pl_rt, sd_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                my_ports = plan.ports_by_chip[coord]
                my_port_crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in my_ports.values()])
                for (dr, l), core in my_ports.items():
                    entries = plan.entries[(dr, l)]
                    pargs = [flags_addr, sem["freed"], len(entries)]
                    sargs = []
                    peer = nxt if dr == "f" else prv
                    opp = ("b" if dr == "f" else "f", l)
                    pv = plan.port_virt[peer][opp]  # the peer chip's opposite port (its own placement)
                    pn = node(peer)
                    sargs += [recv_addr, sem["stream"], sem["ready"], pv.x, pv.y,
                              int(pn.mesh_id), int(pn.chip_id), len(entries)]
                    for c, r, s, i in entries:
                        v = plan.virt[(c, r)]
                        wd = plan.widths[c]
                        half = plan.half_of[c]
                        j = plan.sched[half][s]["send_slot"]  # the receiver's recv slot (same core on the neighbour)
                        nrel = plan.n_relay[half]
                        # recv layout per core: relay items row by row, then the own rows [fwd r0 | bwd r0 | fwd r1 ..]
                        off = (j * bm + i) * wd if j < nrel else (nrel * bm + 2 * i + (j - nrel)) * wd
                        if max(v.x, v.y, off, wd) > 255:
                            raise ValueError("matmul_reduce_scatter: a port entry does not pack into one word")
                        pargs += [v.x | (v.y << 8) | (wd << 16)]  # src x, y, tiles
                        sargs += [v.x | (v.y << 8) | (off << 16) | (wd << 24)]  # dst x, y, recv tile offset, tiles
                    links = list(ttnn.get_forwarding_link_indices(mesh_device, node(coord), pn))
                    sargs += list(ttnn.setup_fabric_connection(mesh_device, node(coord), pn, links[l], program, core))
                    pl_rt[core.x][core.y] = pargs
                    sd_rt[core.x][core.y] = sargs
                kernels += [
                    ttnn.KernelDescriptor(
                        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_port_puller.cpp"),
                        source_type=src,
                        core_ranges=my_port_crs,
                        compile_time_args=[CB_STAGE, ring_tiles, PULL_BATCH, FLAG_STRIDE, ITEM_PAGE],
                        defines=zones,
                        runtime_args=pl_rt,
                        config=_dm("RISCV_1", NOC0),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_port_sender.cpp"),
                        source_type=src,
                        core_ranges=my_port_crs,
                        compile_time_args=[CB_STAGE, ring_tiles, bm, ITEM_PAGE, pkt_tiles],
                        defines=zones,
                        runtime_args=sd_rt,
                        config=_dm("RISCV_0", NOC1),
                    ),
                ]
            program.kernels = kernels
            mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(mr, mc), ttnn.MeshCoordinate(mr, mc))] = program
    return mesh_desc
