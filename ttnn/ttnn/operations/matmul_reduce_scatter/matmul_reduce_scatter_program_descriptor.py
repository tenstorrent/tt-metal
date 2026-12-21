# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host side of matmul_reduce_scatter: the plan, the op-owned resources and the MeshProgramDescriptor.

Plan (op_design.md, "Work Distribution"), from the live device:
  * worker grid gx x gy; the last logical column holds the port cores, the rest is the matmul region, cut into two
    bands of rows: band 0 (East) computes the first half of N, band 1 (West) the second half;
  * a band is `rows` x `cols` cores; core (row, col) owns m_core tile rows of every row block (row_in_block =
    row * m_core) and n_c weight / output columns starting at n0 (the last column of a band takes the remainder);
  * ports: one core per (direction, link); band core i is served by link i % L;
  * ring position s of every chip along cluster_axis; East = s + 1, West = s - 1 (mod G).
Ring step t on chip s: band East computes the East half of row block (s - 1 - t) mod G, band West the West half of
(s + 1 + t) mod G; step 0 starts a chain, step G-1 is the chip's own block.

Op-owned resources, created once per (mesh, plan) and kept for the mesh's lifetime (cached; every call and trace
replay reuses them, and every call leaves the semaphores at 0):
  * `staging`: an L1 tensor height-sharded over the matmul cores, per core [finished: G - 1 pieces | arrival: G - 1
    slots of a piece + 1 tile (its trailer stamp)]; its address is the same on every core and every chip, so a remote
    port lands pieces there; created ZEROED (stamped arrivals: every stamp is 0 between calls);
  * global semaphore `ready` (port cores, the per-call fence).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
READER = str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp")
WRITER = str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp")
COMPUTE = str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp")

# Circular buffers (semantic names in op_design.md). cb_interm is declared LAST: its size differs between core groups
# (packer L1 accumulation needs exactly m_core x n_c tiles), and every CB the multicasts land in must sit at the same
# address on every matmul core.
CB_ACT, CB_W, CB_OUT, CB_FIN, CB_ARR, CB_PORT, CB_INTERM = 0, 1, 3, 4, 5, 6, 2
CB_HOLD = 7  # merged W window: fp32, 2 m_core x n_c (packer L1-acc target of the window; then the step-1 hold)
CB_OUT2 = 8  # output routing (Perf 2): the reader's (NCRISC, NoC1) part of the last step's piece
S_MBOX = 0  # program semaphore id 0, reserved (the port wake moved to the per-core `flags` words, Perf 1);
# the multicasts take the ids after it

MAX_MATMUL_CORES = 110  # Blackhole di/dt limit on concurrently multiplying cores
DEST_TILES_FP32 = 4  # half-sync DEST with fp32_dest_acc_en
KB = 16  # K-block (tiles): one multicast round of A, one compute K-block
KW = 8  # weight rows per multicast round (rotating sender: Kt / KW rounds over the band column's cores)
ACT_DEPTH = 2  # K-blocks of A in flight per core
PORT_GROUP = 4  # chunks per port batch; cb_port holds two batches
# Per-core port wake (Perf 1): per port core, an L1 shard of FLAG_ROWS x 32 uint32 words:
# flag word of served core c at byte 16 c (c < 64), order[] (the reader -> sender chunk order) at byte ORDER_OFF.
FLAG_ROWS, ORDER_OFF, MAX_PORT_CORES = 32, 1024, 64
BF16_TILE, FP32_TILE = 2048, 4096
STAMP_BYTES = 16  # STAMPED ARRIVALS (port_stamp2): the trailer stamp after each piece in its packet
NOC_MAX_BURST_BYTES = 16384  # Blackhole: 256 x 64 B (noc_parameters.h); one burst lands in address order
L1_BYTES = 1536 * 1024  # Blackhole worker L1 (l1_size_per_core is not bound in Python)



def _kb_win(plan):
    """Window K-block: one weight round (kw rows) when it divides kb and Kt, else kb. The window matmul then starts on
    the first weight round, and only one round's compute is left after the last one lands."""
    return plan.kw if plan.kb % plan.kw == 0 and plan.Kt % plan.kw == 0 else plan.kb


FAST_START_HALVINGS = 2  # window round 0 fed / computed as K sub-rounds kb_w / 4, kb_w / 4, kb_w / 2


def _heads(plan):
    """FAST START (Perf 2): (A / compute head, weight head), K tiles / weight rows per sub-round. Window round 0 (kb_w
    K tiles) is fed and computed in graduated K sub-rounds (kb_w / 4, kb_w / 4, kb_w / 2), so the first matmul waits
    for 2 weight rows and 2 A tiles per row instead of a whole round (focus case: first matmul 5.25 -> 2.71 us); the
    weight head is read back to back by the round-0 sender and also carries round 1 (kw rows), so the rotating
    rounds' serial DRAM reads start only once the compute is a whole round in."""
    kbw = _kb_win(plan)
    a, rest = [], kbw
    if kbw == plan.kw:
        for _ in range(FAST_START_HALVINGS):  # halve the remainder: 8 -> 4 | 4 -> 2 | 2 (+ the first piece again)
            if rest % 2:
                break
            a.insert(0, rest // 2)
            rest //= 2
    a = [rest] + a
    w = (a if kbw == plan.kw else [plan.kw]) + ([plan.kw] if plan.Kt // plan.kw >= 2 else [])
    return a, w


def _csv(v):
    return ",".join(str(int(x)) for x in v)


def _defer_at(nkb):
    """Step-2 K-block the deferred add of the held step-1 rows runs before (Perf 1, 1x4 ring: nkb / 2 = 4 and 3
    measure the same, 2 is slower: the add then waits on upstream's step-0 piece)."""
    return nkb // 2


def _zones():
    """Kernel defines turning the permanent stage zones on (MRS_STAGE_ZONES=1 in the environment)."""
    return [("MRS_STAGE_ZONES", "1")] if os.environ.get("MRS_STAGE_ZONES") == "1" else []


NOC0 = ttnn.NOC.RISCV_0_default  # routes +X, then +Y
NOC1 = ttnn.NOC.RISCV_1_default  # routes -Y, then -X
# Matmul cores (Perf 1): the writer (BRISC) and the W multicast run on NoC0, the reader (NCRISC) and the A multicast
# on NoC1. The W load (17.8 MB from DRAM) on NoC1 was NoC-link bound (est. 87.7 us, measured W feed 78 us); on NoC0
# it estimates 48 us, and the whole op measured 213.7 -> 185.3 us with only this swap. Port cores keep reader NoC0,
# fabric sender NoC1.


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _rect(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


@dataclass
class BandCore:
    core: ttnn.CoreCoord
    band: int  # 0 East (first half of N), 1 West
    index: int  # row-major index inside the band
    row_in_block: int
    n0: int
    n_c: int
    sb_w: int


@dataclass
class Plan:
    G: int
    Mt: int
    Kt: int
    Nt: int
    Mb: int
    kb: int
    nkb: int
    kw: int
    m_core: int
    n_max: int
    rows: int
    cols: int
    L: int
    band_cores: list = field(default_factory=list)  # [BandCore]
    ports: dict = field(default_factory=dict)  # (band/direction, link) -> CoreCoord
    chips: dict = field(default_factory=dict)  # mesh coord -> {s, east, west, links: {0: [...], 1: [...]}}

    @property
    def matmul_cores(self):
        return [b.core for b in self.band_cores]

    @property
    def piece_max(self):
        return self.m_core * self.n_max


def out_route(n_c, sb_w, m_core):
    """OUTPUT ROUTING (Perf 2): (w, chunk). The last step's piece tiles [0, w) are written by the writer (BRISC, NoC0,
    cb_out) in pushes of `chunk` tiles, [w, piece) by the reader (NCRISC, NoC1, cb_out2; idle once its A feed is done).
    Multi-subblock cores: the reader takes the last subblock (the last one finished on the early chain and the
    K-block-outer steps: the output tail), the writer the others, a subblock at a time as they finish. A lone-subblock
    core (n_sub 1) packs its piece at once: half to each. Measured (out_write_split, 110 cores' output burst at once,
    6 tiles each): NoC0 alone 7.19 us, NoC1 alone 4.04, split 3.62."""
    piece = m_core * n_c
    if m_core * (n_c // sb_w) >= 2:
        return piece - sb_w, sb_w
    w = piece - piece // 2
    return w, w


def _out_cb_tiles(plan):
    """(cb_out, cb_out2) pages: the largest writer / reader part over the matmul cores (at least 1 page each)."""
    w = [out_route(b.n_c, b.sb_w, plan.m_core)[0] for b in plan.band_cores]
    r = [plan.m_core * b.n_c - x for b, x in zip(plan.band_cores, w)]
    return max(1, max(w)), max(1, max(r))


def _sb_w(n_c, m_core):
    """Widest subblock width dividing n_c within the fp32 DEST half (subblock height 1, m_core subblocks of rows)."""
    return max(d for d in range(1, DEST_TILES_FP32 + 1) if n_c % d == 0)


def _fabric_wraps(fabric_config, cluster_axis):
    fc = ttnn.FabricConfig
    if fabric_config in (fc.FABRIC_2D_TORUS_XY, fc.FABRIC_1D_RING):
        return True
    if fabric_config == fc.FABRIC_2D_TORUS_X:
        return cluster_axis == 1
    if fabric_config == fc.FABRIC_2D_TORUS_Y:
        return cluster_axis == 0
    return False


_PLAN_CACHE = {}


def make_plan(mesh_device, *, cluster_axis, topology, num_links, Mt, Kt, Nt):
    key = (id(mesh_device), cluster_axis, str(topology), num_links, Mt, Kt, Nt)
    if key in _PLAN_CACHE:
        return _PLAN_CACHE[key][1]
    rows_m, cols_m = tuple(mesh_device.shape)
    G = (rows_m, cols_m)[cluster_axis]
    if G < 2:
        raise ValueError(f"matmul_reduce_scatter: cluster_axis={cluster_axis} has {G} device(s); nothing to reduce")
    if topology != ttnn._ttnn.operations.ccl.Topology.Ring:
        raise ValueError("matmul_reduce_scatter: only the Ring schedule is built")
    if G < 3:
        raise ValueError("matmul_reduce_scatter: a ring needs at least 3 devices")
    fabric_config = ttnn.get_fabric_config(mesh_device)
    if not _fabric_wraps(fabric_config, cluster_axis):
        raise ValueError(f"matmul_reduce_scatter: Ring along axis {cluster_axis} needs a fabric config that wraps it, "
                         f"the mesh runs {fabric_config}")
    if Mt % G:
        raise ValueError(f"matmul_reduce_scatter: M = {Mt * 32} does not split into {G} tile-aligned row blocks")
    if Nt % 2:
        raise ValueError(f"matmul_reduce_scatter: N = {Nt * 32} tiles must split into two halves (ring directions)")

    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    chips = {}
    for r in range(rows_m):
        for c in range(cols_m):
            s = (r, c)[cluster_axis]
            step = lambda k: ((r, (s + k) % G) if cluster_axis == 1 else ((s + k) % G, c))
            east, west = step(1), step(-1)
            links = {}
            for d, peer in ((0, east), (1, west)):
                avail = list(ttnn.get_forwarding_link_indices(mesh_device, node((r, c)), node(peer)))
                if not avail:
                    raise ValueError(f"matmul_reduce_scatter: no fabric route {(r, c)} -> {peer} (no wrap link?)")
                want = len(avail) if num_links is None else num_links
                if want > len(avail):
                    raise ValueError(f"matmul_reduce_scatter: num_links={num_links} but {(r, c)} -> {peer} has "
                                     f"{len(avail)} usable link(s)")
                links[d] = avail[:want]
            chips[(r, c)] = dict(s=s, east=east, west=west, links=links)
    L = min(len(v) for ch in chips.values() for v in ch["links"].values())

    grid = mesh_device.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    Mb = Mt // G
    band_rows, band_cols = gy // 2, gx - 1
    m_core = -(-Mb // band_rows)
    if Mb % m_core:
        raise ValueError(f"matmul_reduce_scatter: {Mb} tile rows per block do not split evenly over the band rows")
    rows = Mb // m_core
    half = Nt // 2
    n_max = -(-half // band_cols)
    cols = -(-half // n_max)
    if 2 * rows * cols > MAX_MATMUL_CORES:
        raise ValueError(f"matmul_reduce_scatter: {2 * rows * cols} matmul cores exceed {MAX_MATMUL_CORES}")
    # a packet = one core's piece + its 16 B trailer stamp, and must stay ONE NoC burst (its bytes then land in
    # address order: the stamp lands last)
    max_payload = min(ttnn.get_tt_fabric_max_payload_size_bytes(), NOC_MAX_BURST_BYTES)
    if m_core * n_max * BF16_TILE + STAMP_BYTES > max_payload:
        raise ValueError(f"matmul_reduce_scatter: a core's piece ({m_core} x {n_max} tiles) + its stamp exceeds one "
                         f"fabric packet / NoC burst ({max_payload} B)")
    if m_core > DEST_TILES_FP32:
        raise ValueError("matmul_reduce_scatter: more than 4 tile rows per core per block")
    kb = KB if Kt % KB == 0 else next(k for k in (8, 4, 2, 1) if Kt % k == 0)

    band_cores = []
    for band in (0, 1):
        for row in range(rows):
            for col in range(cols):
                n0 = band * half + col * n_max
                n_c = min(n_max, band * half + half - n0)
                band_cores.append(BandCore(core=ttnn.CoreCoord(col, band * band_rows + row), band=band,
                                           index=row * cols + col, row_in_block=row * m_core, n0=n0, n_c=n_c,
                                           sb_w=_sb_w(n_c, m_core)))
    ports = {}
    for band in (0, 1):
        for l in range(L):
            ports[(band, l)] = ttnn.CoreCoord(gx - 1, band * band_rows + (2 * l + 1) * band_rows // (2 * L))

    kw = KW if Kt % KW == 0 else kb
    plan = Plan(G=G, Mt=Mt, Kt=Kt, Nt=Nt, Mb=Mb, kb=kb, nkb=Kt // kb, kw=kw, m_core=m_core, n_max=n_max, rows=rows,
                cols=cols, L=L, band_cores=band_cores, ports=ports, chips=chips)
    _check_l1(mesh_device, plan)
    _PLAN_CACHE[key] = (mesh_device, plan)
    return plan


def _l1_need(plan, act_tiles, w_tile=1088):
    """Bytes of L1 per matmul core: CBs (act ring of `act_tiles`, resident W, out, interm, hold) + staging shard."""
    cbs = (act_tiles * BF16_TILE + plan.Kt * plan.n_max * w_tile + plan.piece_max * FP32_TILE
           + sum(_out_cb_tiles(plan)) * BF16_TILE + 2 * plan.piece_max * FP32_TILE)
    return cbs + (plan.G - 1) * (2 * plan.piece_max + 1) * BF16_TILE  # staging: finished + stamped arrival slots


def _l1_budget(mesh_device):
    return L1_BYTES - ttnn._ttnn.device.GetAllocatorBaseAddress(mesh_device, ttnn.BufferType.L1)


def _check_l1(mesh_device, plan, w_tile=1088):
    """W-resident regime predicate (op_design.md, L1 ledger): every matmul core's CBs + the staging shard fit L1."""
    budget = _l1_budget(mesh_device)
    need = _l1_need(plan, ACT_DEPTH * 2 * plan.m_core * plan.kb, w_tile)
    if need > budget:
        raise ValueError(f"matmul_reduce_scatter: W-resident plan needs {need} B of L1 per core, "
                         f"{budget} B usable (the W-streamed regime is not built)")


# DEST-resident K (the compute's steps 2 .. G-1) runs on every multi-subblock core whose deep cb_act ring (a whole step
# of A + one K-block, so the step's A stays fronted while its subblocks re-read it) fits L1. No compute-bound gate:
# with the A feed on NoC1 (~181 cycles per A tile: A-RD + A-MC zones, focus case) it measured a win in every cell,
# including the A-feed-bound ones (eval/ccl_perf fastest chip, DEST-resident vs K-block-outer, both row MOP):
# 1280x4096x2048 HiFi4 n_c 3 -6.3 us, 1280x4096x1024 HiFi4 n_c 2 (128 cycles of matmul per A tile) -4.0 us,
# 640x4096x4096 HiFi2 -1.0 us: the deep ring lets the A feed run a step ahead instead of 2 K-blocks.
_PHASES = {"LoFi": 1, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}


# EARLY chain gate (Perf 2, chain_early_finish; eval/ccl_perf fastest / slowest us vs the deferred chain, 5 exp each).
# The early chain makes every slot half a step earlier and finalizes the last step from its middle on, so the last
# arrival must land by the last step's middle and half a step of matmul follows it. Where a ring step is short against
# one transport hop (a port's pieces of one step at the measured port rate) the chain binds and that half step is
# added: 640x4096x4096 HiFi2 (step 18.2 us, hop 19.7) +2.6 / +12.1, Kt 64 (18.2 / 19.7) -0.3 / +4.6, Kt 32
# (9.1 / 19.7) -1.1 / +4.7. Where the step covers it the output write moves under the matmul: focus HiFi4 (36.4 / 19.7)
# -2.7 .. -2.8 (3 pairs; slowest within its run-to-run spread), 1280x4096x2048 (36.4 / 19.7) -2.9 / +1.7,
# 1280x4096x1024 (24.3 / 9.4) -0.3 / -1.4, 640x4096x3520 (30.3 / 16.4) -4.3 / -4.7, 640x5120x4096 (45.5 / 19.7)
# -2.1 / -0.7, 1280x6144x2048 (54.6 / 19.7) -1.4 / -0.3. The threshold sits between the two groups (step / hop
# 0.46 .. 0.93 lose, 1.85 .. 2.78 win).
PORT_BYTES_PER_US = 17500  # a port's measured send rate (Perf 2 zones: 28 x 12 KB pieces per step in ~17-20 us)
EARLY_STEP_PER_HOP = 1.3


def early_chain(plan, math_fidelity):
    """The early chain's gate: G >= 4 and one ring step's matmul (at the HiFi peak) covers EARLY_STEP_PER_HOP
    transport hops (a port's pieces of one step at PORT_BYTES_PER_US)."""
    phases = _PHASES.get(str(math_fidelity).rsplit(".", 1)[-1], 4)
    t_step = plan.m_core * plan.n_max * plan.Kt * 16 * phases / 1350.0
    per_port = -(-plan.rows * plan.cols // plan.L)
    hop = per_port * plan.piece_max * BF16_TILE / PORT_BYTES_PER_US
    return plan.G >= 4 and t_step >= EARLY_STEP_PER_HOP * hop


def act_plan(mesh_device, plan, w_tile=1088):
    """(dest_k_multi, cb_act tiles). The ring is a whole number of window rounds (2 m_core kb_w tiles) and of step
    K-blocks (m_core kb tiles), so neither ever straddles the wrap. Lone-subblock cores run DEST-resident K on any
    depth (they pop each K-block as they consume it)."""
    multi = any(plan.m_core * (b.n_c // b.sb_w) > 1 for b in plan.band_cores)
    base = ACT_DEPTH * 2 * plan.m_core * plan.kb
    depth = plan.nkb + 1
    while (depth * plan.kb) % (2 * _kb_win(plan)):
        depth += 1
    tiles = depth * plan.m_core * plan.kb
    if not multi:
        return False, base
    if tiles <= base:
        return True, base
    if _l1_need(plan, tiles, w_tile) <= _l1_budget(mesh_device):
        return True, tiles
    return False, base


# Window feed balance. The window runs in groups of ONE weight round (subblock-outer, one packer-L1-acc pack per
# subblock and round; the deferred drain makes a round boundary free: Perf 2, window_fast_start), so its only
# rate-dependent choice is how the A feed is throttled. c: the widest core's matmul per window round at WIN_EFF of
# peak (measured window: 5.1 us per round, n_c 6, HiFi4); w: one round of the whole weight (kw x Nt tiles) at the
# measured W-feed rate (17.8 MB in ~60 us).
WIN_EFF = 0.9
W_FEED_BYTES_PER_CYCLE = 220


def _win_rates(plan, n_c, math_fidelity, w_tile=1088):
    """(c, w) cycles per window round: the core's matmul (at WIN_EFF of peak) and the whole weight round's feed."""
    phases = _PHASES.get(str(math_fidelity).rsplit(".", 1)[-1], 4)
    c = 2 * plan.m_core * n_c * _kb_win(plan) * 16 * phases / WIN_EFF
    w = plan.Nt * plan.kw * w_tile / W_FEED_BYTES_PER_CYCLE
    return c, w


def window_compute_bound(plan, math_fidelity, w_tile=1088):
    """The window's compute (widest core) is slower than the weight feed: c > w."""
    c, w = _win_rates(plan, plan.n_max, math_fidelity, w_tile)
    return c > w


def window_a_reserve(plan, act_tiles, math_fidelity, w_tile=1088):
    """Tiles the window's A sender reserves per round. Where the window is W-bound (the widest core's matmul per round
    c <= the weight round w) the A feed is held to the base ring's worth of rounds in flight, so its DRAM reads do not
    race ahead into the weight feed's time (640x4096x4096 HiFi2: -1.1 us); where the window is compute-bound the A feed
    reserves one round at a time (holding it to the ring there measured +1.2 us at HiFi4) and is paced on the weight
    feed instead (window_a_pace)."""
    win_tiles = 2 * plan.m_core * _kb_win(plan)
    if window_compute_bound(plan, math_fidelity, w_tile):
        return win_tiles
    return max(win_tiles, act_tiles - (ACT_DEPTH * 2 * plan.m_core * plan.kb // win_tiles - 1) * win_tiles)


def window_a_pace(plan, math_fidelity, w_tile=1088):
    """A PACING (Perf 2, window_fast_start): cb_w tiles per weight round on the A senders (band column 0, n_c = n_max)
    where the window is compute-bound, else 0 (no pacing). Paced, the sender reads window round b's A only once weight
    round b - 1 has landed on it, so at the start the A reads leave the DRAM to the weight feed (the window is weight-
    bound there) and later run a round ahead. Measured: focus HiFi4 part of fast start's -3.3 us; ungated at HiFi2
    (W-bound window, where window_a_reserve's throttle applies instead) +2.9 us."""
    if not window_compute_bound(plan, math_fidelity, w_tile):
        return 0
    return plan.kw * plan.n_max


_RES_CACHE = {}


def resources(mesh_device, plan):
    """(staging tensor, ready global sem, mcast A, mcast W), created once per mesh and plan.
    Creating a global semaphore writes its initial value with a blocking write: no host synchronize is needed."""
    key = (id(mesh_device), id(plan))
    if key in _RES_CACHE:
        return _RES_CACHE[key][1]
    matmul = plan.matmul_cores
    mm_crs = _crs(matmul)
    import torch

    # [finished: G - 1 pieces | arrival: G - 1 slots of piece + 1 tile], ZEROED: the arrival stamps start at 0
    shard = ((plan.G - 1) * (2 * plan.piece_max + 1) * 32, 32)
    staging = ttnn.from_torch(
        torch.zeros((len(matmul) * shard[0], 32), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(mm_crs, shard, ttnn.ShardOrientation.ROW_MAJOR),
        ),
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )

    port_crs = _crs(list(plan.ports.values()))
    flags = ttnn.from_torch(
        torch.zeros((len(plan.ports) * FLAG_ROWS, 32), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(port_crs, (FLAG_ROWS, 32), ttnn.ShardOrientation.ROW_MAJOR),
        ),
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    ready = ttnn.create_global_semaphore(mesh_device, _crs(list(plan.ports.values())), 0)
    region = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, b * (mesh_device.compute_with_storage_grid_size().y // 2)),
                        ttnn.CoreCoord(plan.cols - 1, b * (mesh_device.compute_with_storage_grid_size().y // 2)
                                       + plan.rows - 1)) for b in (0, 1)])
    mc_a = ttnn.Mcast(mesh_device, ttnn.McastConfig(noc=NOC1, handshake=True), region, plan.cols,
                      ttnn.McastFixedSenderConfig(), ttnn.McastCoreOrder.RowMajor)
    mc_w = ttnn.Mcast(mesh_device, ttnn.McastConfig(noc=NOC0, handshake=True), region, plan.rows,
                      ttnn.McastRotatingSenderConfig(), ttnn.McastCoreOrder.ColumnMajor)
    res = dict(staging=staging, ready=ready, mc_a=mc_a, mc_w=mc_w, flags=flags)
    _RES_CACHE[key] = (mesh_device, res)
    return res


def _cb(index, total, cores, dtype, page):
    return ttnn.CBDescriptor(total_size=total, core_ranges=cores,
                             format_descriptors=[ttnn.CBFormatDescriptor(index, dtype, page)])


def create_mesh_program_descriptor(mesh_device, plan, res, a, w, out, *, math_fidelity, math_approx_mode):
    G, kb, nkb, m_core = plan.G, plan.kb, plan.nkb, plan.m_core
    a_tile, w_tile = int(a.buffer_page_size()), int(w.buffer_page_size())
    staging = res["staging"]
    stage_addr = int(staging.buffer_address())
    slot_bytes = (G - 1) * plan.piece_max * BF16_TILE
    arr_bytes = (G - 1) * (plan.piece_max + 1) * BF16_TILE  # arrival slots: piece + the stamp's tile
    fin_addr, arr_addr = stage_addr, stage_addr + slot_bytes
    ready_sem = int(ttnn.get_global_semaphore_address(res["ready"]))
    flags_addr = int(res["flags"].buffer_address())
    a_addr, w_addr, out_addr = int(a.buffer_address()), int(w.buffer_address()), int(out.buffer_address())
    virt = lambda c: mesh_device.worker_core_from_logical_core(c)
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    o_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

    matmul = plan.matmul_cores
    mm_crs = _crs(matmul)
    port_cores = list(plan.ports.values())
    a_senders = [b for b in plan.band_cores if b.core.x == 0]
    a_recvs = [b for b in plan.band_cores if b.core.x != 0]
    port_of = {(b.core.x, b.core.y): plan.ports[(b.band, b.index % plan.L)] for b in plan.band_cores}
    serves = {key: [b for b in plan.band_cores if b.band == key[0] and b.index % plan.L == key[1]]
              for key in plan.ports}
    slot_of = {(b.core.x, b.core.y): i for members in serves.values() for i, b in enumerate(members)}
    assert max(len(m) for m in serves.values()) <= MAX_PORT_CORES
    n_groups = sorted({b.n_c for b in plan.band_cores})
    dest_k, act_tiles = act_plan(mesh_device, plan, w_tile)
    win_reserve = window_a_reserve(plan, act_tiles, math_fidelity, w_tile)
    a_head, w_head = _heads(plan)
    a_pace = window_a_pace(plan, math_fidelity, w_tile)
    early = early_chain(plan, math_fidelity)

    mesh_desc = ttnn.MeshProgramDescriptor()
    for coord, ch in plan.chips.items():
        s = ch["s"]
        blocks = {0: [(s - 1 - t) % G for t in range(G)], 1: [(s + 1 + t) % G for t in range(G)]}
        program = ttnn.ProgramDescriptor()
        program.semaphores = [ttnn.SemaphoreDescriptor(id=S_MBOX, core_type=ttnn.CoreType.WORKER,
                                                       core_ranges=_crs(matmul + port_cores), initial_value=0)]
        cbs = [
            _cb(CB_ACT, act_tiles * a_tile, mm_crs, a.dtype, a_tile),
            _cb(CB_W, plan.Kt * plan.n_max * w_tile, mm_crs, w.dtype, w_tile),
            _cb(CB_OUT, _out_cb_tiles(plan)[0] * BF16_TILE, mm_crs, ttnn.bfloat16, BF16_TILE),
            _cb(CB_OUT2, _out_cb_tiles(plan)[1] * BF16_TILE, mm_crs, ttnn.bfloat16, BF16_TILE),
            ttnn.cb_descriptor_from_sharded_tensor(CB_FIN, staging, address_offset=0, total_size=slot_bytes),
            ttnn.cb_descriptor_from_sharded_tensor(CB_ARR, staging, address_offset=slot_bytes, total_size=arr_bytes),
            _cb(CB_PORT, 2 * PORT_GROUP * (plan.piece_max + 1) * BF16_TILE, _crs(port_cores), ttnn.bfloat16,
                BF16_TILE),
        ]
        for n_c in n_groups:
            cores = [b.core for b in plan.band_cores if b.n_c == n_c]
            cbs.append(_cb(CB_INTERM, m_core * n_c * FP32_TILE, _crs(cores), ttnn.float32, FP32_TILE))
        for n_c in n_groups:
            cores = [b.core for b in plan.band_cores if b.n_c == n_c]
            cbs.append(_cb(CB_HOLD, 2 * m_core * n_c * FP32_TILE, _crs(cores), ttnn.float32, FP32_TILE))
        program.cbs = cbs

        # ---- matmul cores: reader (A feed) ----
        def reader(members, sender):
            rt = ttnn.RuntimeArgs()
            for b in members:
                rt[b.core.x][b.core.y] = [a_addr, b.row_in_block, plan.Mb] + blocks[b.band] + [
                    out_addr, b.n0, b.n_c, out_route(b.n_c, b.sb_w, m_core)[0]]
            return ttnn.KernelDescriptor(
                kernel_source=READER, core_ranges=_crs([b.core for b in members]),
                defines=_zones() + [("MRS_KB_WIN", str(_kb_win(plan))), ("MRS_WIN_RESERVE", str(win_reserve)),
                                    ("MRS_A_HEAD", _csv(a_head)), ("MRS_W_CB", str(CB_W)),
                                    ("MRS_A_PACE", str(a_pace if sender else 0))],
                compile_time_args=[CB_ACT, kb, nkb, m_core, plan.Kt, G, int(sender), CB_OUT2, plan.Nt] + a_ct + o_ct,
                runtime_args=rt, config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=NOC1))

        # ---- matmul cores: writer (W feed, hand-offs, output) ----
        def writer(members):
            rt = ttnn.RuntimeArgs()
            for b in members:
                pv = virt(port_of[(b.core.x, b.core.y)])
                rt[b.core.x][b.core.y] = [w_addr, out_addr, b.n0, b.n_c, b.row_in_block, pv.x, pv.y,
                                          flags_addr + 16 * slot_of[(b.core.x, b.core.y)],
                                          *out_route(b.n_c, b.sb_w, m_core)]
            return ttnn.KernelDescriptor(
                kernel_source=WRITER, core_ranges=_crs([b.core for b in members]),
                defines=_zones() + [("MRS_W_HEAD", _csv(w_head))],
                compile_time_args=[CB_W, CB_FIN, CB_OUT, CB_ARR, plan.kw, plan.Kt // plan.kw, m_core, plan.Nt, G,
                                   S_MBOX] + w_ct + o_ct,
                runtime_args=rt, config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=NOC0))

        assert not a_pace or all(b.n_c == plan.n_max for b in a_senders)  # the pace counts n_max-wide rounds
        rd_s, rd_r = reader(a_senders, True), reader(a_recvs, False)
        wr = writer(plan.band_cores)
        crt = ttnn.RuntimeArgs()
        for b in plan.band_cores:
            crt[b.core.x][b.core.y] = [b.n_c, b.sb_w, _defer_at(nkb), out_route(b.n_c, b.sb_w, m_core)[0]]
        compute = ttnn.KernelDescriptor(
            kernel_source=COMPUTE, core_ranges=mm_crs, defines=_zones() + [("MRS_A_HEAD", _csv(a_head))],
            compile_time_args=[CB_ACT, CB_W, CB_INTERM, CB_OUT, CB_FIN, CB_ARR, kb, nkb, m_core, G, CB_HOLD,
                               _kb_win(plan), int(dest_k), int(early), CB_OUT2],
            runtime_args=crt,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=math_fidelity, fp32_dest_acc_en=True,
                                                math_approx_mode=math_approx_mode))
        res["mc_a"].attach(program, "act", [rd_s, rd_r], S_MBOX + 1)
        res["mc_w"].attach(program, "wt", [wr], res["mc_a"].next_semaphore_id())

        # ---- port cores ----
        # Fabric connection args go LAST (build_from_args reads them from the cursor); the setup adds the
        # connection's semaphores on the port core at the lowest free ids (S_MBOX is taken, the multicast ids live
        # on the matmul cores only).
        prt, pst = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for (band, l), core in sorted(plan.ports.items(), key=lambda kv: kv[0]):
            members = serves[(band, l)]
            core_words = []
            for b in members:
                v = virt(b.core)
                core_words += [v.x, v.y, m_core * b.n_c]
            prt[core.x][core.y] = [fin_addr, flags_addr, len(members)] + core_words
            peer = ch["east"] if band == 0 else ch["west"]
            pv = virt(plan.ports[(1 - band, l)])
            pn = node(peer)
            fabric = list(ttnn.setup_fabric_connection(mesh_device, node(coord), pn, ch["links"][band][l], program,
                                                       core))
            pst[core.x][core.y] = [flags_addr, arr_addr, ready_sem, pv.x, pv.y, int(pn.mesh_id),
                                   int(pn.chip_id), len(members)] + core_words + fabric
        port_reader = ttnn.KernelDescriptor(
            kernel_source=READER, core_ranges=_crs(port_cores),
            compile_time_args=[CB_PORT, plan.piece_max + 1, PORT_GROUP, G - 1, S_MBOX, BF16_TILE, ORDER_OFF],
            defines=[("MRS_PORT", "1")] + _zones(), runtime_args=prt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=NOC0))
        port_sender = ttnn.KernelDescriptor(
            kernel_source=WRITER, core_ranges=_crs(port_cores),
            compile_time_args=[CB_PORT, plan.piece_max + 1, PORT_GROUP, G - 1, BF16_TILE, ORDER_OFF],
            defines=[("MRS_PORT", "1")] + _zones(), runtime_args=pst,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=NOC1))
        program.kernels = [rd_s, rd_r, wr, compute, port_reader, port_sender]
        r, c = coord
        mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    return mesh_desc


def dispatch(a, w, *, cluster_axis, scatter_dim, topology, num_links, math_fidelity, math_approx_mode,
             memory_config):
    mesh_device = a.device()
    a_shape, w_shape = list(a.shape), list(w.shape)
    M, K, N = a_shape[-2], a_shape[-1], w_shape[-1]
    plan = make_plan(mesh_device, cluster_axis=cluster_axis, topology=topology, num_links=num_links,
                     Mt=M // 32, Kt=K // 32, Nt=N // 32)
    res = resources(mesh_device, plan)
    out_shape = a_shape[:-2] + [M // plan.G, N]
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device,
                                         memory_config)
    desc = create_mesh_program_descriptor(mesh_device, plan, res, a, w, out, math_fidelity=math_fidelity,
                                          math_approx_mode=math_approx_mode)
    return ttnn.generic_op([a, w, res["staging"], res["flags"], out], desc)
