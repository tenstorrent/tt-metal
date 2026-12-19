"""MoE decode stage as roles of a fused block program (tt/fused/program.py FusedProgram; kernels/moe_*_role.cpp).

Dataflow per chip (rank r of TP; R rows per [R,32] tile, RT row tiles, B tokens; EPC = 512/TP experts and
S = 24/TP latent tiles per chip):

  J_gate (framework streamer, HiFi) -> logits landing on the ROUTER cores ([RT][EPC/32] fp32, program sem)
  ROUTER core t (token t): sigmoid + bias, top-10 of the chip's EPC keys -> candidate record -> RED cand[r][t]
  RED: line all-gather of the B records -> relay (one multicast of the [TP][B] table) -> ROUTER: k-way merge of the
       TP records -> route record {ids, n, wts} -> multicast to the EXPERT cores' routes landing [t]
  J_down (framework) -> RED x landing, this chip's S tiles of each row tile; RED: line all-gather -> relay (one
       multicast of x [RT][24] bf16) -> EXPERT cores
  EXPERT worker (2 per DRAM bank): union U of the routes, streams its 2 hidden tiles of every expert in U,
       y += (act(x W1^T) * w) W2^T -> PART landing of the COMBINE cores (3 latent tiles each)
  COMBINE core k: sum of the 16 worker partials -> RED (acc landing [r] for this chip's slice, else the send buffer
       for the owning chip)
  RED: reduce-scatter (fabric unicast of the other chips' slices) -> s = sum; stats = rowsum(round(s^2)) ->
       line all-gather of the stats tiles -> rn = round(s * rsqrt(sum stats / 768 + eps) * gamma) -> J_up input
       landing (the framework's Dest)

Landings (logits, x, cand, routes, acc, stats) are program landings (static CBs of the MoE FFN program, FusedProgram.
landing; L1 contract), or with NCF_LANDINGS=resident / MoEResident(mode="resident") model-lifetime grid L1 tensors
(host-written in the standalone test). Cross-chip writes (cand, x, acc, stats: all by the RED cores) follow the
entry handshake (tt/fused/README.md): each RED core announces at its start to the peers' RED cores (BRISC forward,
NCRISC backward, entry_sem on the RED core); the RED NCRISC waits for the TP-1 announcements before the first send
and releases the BRISC by a local semaphore. Cross-chip arrivals count on global semaphores on the RED core (reset
by it).
"""
from __future__ import annotations

import os
import struct

import torch

import ttnn

from ..fused.hub import rows_for
from dataclasses import dataclass

from ..fused.program import CB, MAX_CB, Role, Variant, cb_addr, crs, rects, tile_bytes
from ..fused.streamer import Dest, noc_xy
from . import layout as L

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
REC = 192  # candidate record bytes (router_stage.hpp CAND_WORDS * 4)
NSUB_MAX = 4  # sub-routers per token (router K-split; moe_router_role.cpp)
# SFPU passes only over the rows an [R,32] operand occupies (moe_sfpu.h it_for). Default on after jobs moe_rows2
# (eda7944: test_moe_ffn B=1 PASS 93.1 -> 89.4 us/program, test_moe_role B=1/2/4 routes exact) and moe_stepab (b404fa1:
# test_decode_step B=1 and B=16 accuracy identical to the flag off; with the all-gather tail B=1 5.469 -> 5.309 ms/step,
# B=16 20.92 / 20.94 ms, unchanged). NEMO_MOE_SFPU_ROWS=0 turns it off.
SFPU_DEFINES = [("MOE_SFPU_ROWS", "1")] if os.environ.get("NEMO_MOE_SFPU_ROWS", "1") == "1" else []
# Tail as ONE all-gather (B = 1 only): every chip multicasts its whole 24-tile partial; each RED core sums the TP
# planes for all 24 tiles (3 SFPU passes over [8,32] views of the [1,32] tiles), takes the row sum of squares itself
# and norms its slice: no reduce-scatter + stats all-gather (two fabric rounds -> one). Default on after jobs
# moe_tailag (bf2f649: test_moe_ffn B=1 PASS, z identical, 93.1 -> 90.5 us/program), moe_rows2 (with SFPU rows 87.9) and
# moe_stepab (b404fa1: test_decode_step B=1 accuracy identical, 5.469 -> 5.309 ms/step). NEMO_MOE_TAIL_AG=0 turns it off.
TAIL_AG = os.environ.get("NEMO_MOE_TAIL_AG", "1") == "1"
# NEMO_MOE_PHASE_PROF=1 (diagnostic): the expert TRISCs record per-thread phase cycles (moe_expert_role.cpp)
PHASE_DEFINES = [("MOE_PHASE_PROF", "1")] if os.environ.get("NEMO_MOE_PHASE_PROF", "0") == "1" else []
# NEMO_MOE_COMB_EARLY=1 (opt-in): the combine cores sum the workers' partials in worker order as they arrive (one flag
# word per worker after the partials) instead of after the last one (B=16 EPB=4: 14.6 us after the last partial)
COMB_EARLY = os.environ.get("NEMO_MOE_COMB_EARLY", "0") == "1"
COMB_DEFINES = [("MOE_COMB_EARLY", "1")] if COMB_EARLY else []
# Head chain, B > 1 (opt-in): each token's merge router multicasts its route record straight to the experts' bounding
# box (as at B = 1) and the experts wait for B records, instead of the relay through the lead combine core (wait for
# all B, then one multicast): removes the relay hop (route sent -> routes relayed 2.3 us at B=16 EPB=4, moe_epb16).
ROUTE_DIRECT = os.environ.get("NEMO_MOE_ROUTE_DIRECT", "0") == "1"
# Expert W2 y packs (opt-in): the 12 L1-accumulating [R,32] y tiles of a DEST half in one block pack MOP instead of
# 12 pack_tile calls (each ends in a draining Last PACR). moe_prof16: the packer is the busiest expert thread at B=16
# (~1.64 us per touch in W2); bound <= 26 us/program (reads phase 213.7 vs DRAM floor 187.4). LoFi path only.
YBLOCK = os.environ.get("NEMO_MOE_YBLOCK", "0") == "1"
# Probe (opt-in): RED BRISC sends its forward x only after this chip has every peer's candidate records (NCRISC GWAIT
# -> SIGNAL). In-step B=16 traces show the middle chips (1, 2) get all candidates ~9 us after the end chips (0, 3),
# with the forward x stream sent right behind the candidates; this tests whether that traffic delays them.
RED_XAFTER = os.environ.get("NEMO_MOE_RED_XAFTER", "0") == "1"
YBLOCK_DEFINES = [("MOE_YBLOCK", "1")] if YBLOCK else []
# Router finalize (opt-in, NEMO_MOE_FINAL2=1): the merge router's k-way merge of the TP * NSUB candidate records as a
# tournament (merge_tree.hpp, same picks; host check tests/host_merge_tree.cpp), and at B = 1 a two-phase route record:
# ids + n multicast first (the expert readers start on them), the softfloat weight normalisation after, in a second
# write the expert BRISC waits for. In-step B=1 (moe_b1head): candidates in -> merged + weighted 3.58 us, -> route at the
# experts ~1.1 us more, on the head's critical path while DRAM is idle (streamer reads end ~20.8 us, experts go 23.1).
FINAL2 = os.environ.get("NEMO_MOE_FINAL2", "0") == "1"
# RED TRISC trims for the all-gather tail (default on, NEMO_MOE_RED2=0 restores; B = 1): the row sum of the 24 squared tiles as ONE
# K-block custom_mm (kt = 24 over 24 J tiles in cb_j, same accumulation order as 24 kt = 1 calls) and rs = rsqrt(..)
# computed in each norm pass's DEST slot (no rs pack / unpack pass). In-step B=1 (moe_b1head): acc landed -> rn 4.3 us.
# moe_tail1: bit-identical (z and whole-step logits sha), -0.96 us/program, -0.019 ms/step.
RED2 = os.environ.get("NEMO_MOE_RED2", "1") == "1"
# Expert weights pushed per unit (default on, NEMO_MOE_UPUSH=0 restores): the reader reads each expert's units on
# their own transaction ids and pushes each unit as it lands; the TRISCs start an expert's W1 on its first unit. In-step B=1
# (moe_b1head): the last expert's compute starts only after its whole 104 KB block (drain 1.7 us after reads done).
# moe_upush: bit-identical (B=1 and B=16 z sha, logits sha), B=1 -0.010 ms/step; U = 1 at B=16 (same pushes).
UPUSH = os.environ.get("NEMO_MOE_UPUSH", "1") == "1"
UPUSH_DEFINES = [("MOE_UPUSH", "1")] if UPUSH else []


def final2_defines(B):
    return ([("MOE_FINAL2", "1")] + ([("MOE_ROUTE2", "1")] if B == 1 else [])) if FINAL2 else []


def tail_ag(R, RT, TP):
    return TAIL_AG and R == 1 and RT == 1 and TP > 1


@dataclass
class ViewsCB(CB):
    """One L1 allocation under several CB ids, each with its own tile shape (views: [(id, dtype, tile)]): the
    [8,32] view packs 8 latent [1,32] tiles at once, the [1,32] view feeds the per-tile matmul / norm."""

    ids: tuple = ()
    views: tuple = ()

    def descriptor(self, chip_tensor=None):
        return ttnn.CBDescriptor(
            total_size=self.page * self.pages,
            core_ranges=crs(self.cores),
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=tile_bytes(dt, tl[0]),
                                        tile=ttnn.TileDescriptor(tl[0], tl[1], False))
                for i, dt, tl in self.views
            ],
        )


def views_cb(prog, name, cores, nbytes, views):
    """ViewsCB with the lowest free ids on `cores`; views: [(dtype, tile)] -> list of ids (same order)."""
    if name in prog.cbs:
        raise ValueError(f"CB {name} allocated twice")
    mine = {(c.x, c.y) for c in cores}
    used = set()
    for o in prog.cbs.values():
        if mine & {(c.x, c.y) for c in o.cores}:
            used.update(getattr(o, "ids", ()) or (o.id,))
            used.add(o.pad_id)
    ids = []
    for _ in views:
        i = next(i for i in range(MAX_CB + 1) if i not in used and i not in ids)
        if i >= MAX_CB:
            raise ValueError(f"out of CB ids ({MAX_CB}) for {name}")
        ids.append(i)
    for dt, tl in views:
        assert nbytes % tile_bytes(dt, tl[0]) == 0, (name, dt, tl)
    vs = tuple((i, dt, tl) for i, (dt, tl) in zip(ids, views))
    prog.cbs[name] = ViewsCB(ids[0], name, list(cores), nbytes, 1, views[0][0], views[0][1], None, ids=tuple(ids),
                             views=vs)
    return ids


def router_split(B, TP=4):
    """Sub-routers per token: the chip's EPC/32 logit tiles split over NSUB cores at small B (the sigmoid and the
    top-k scan are on the MoE head's critical path); NEMO_MOE_RSPLIT overrides."""
    env = os.environ.get("NEMO_MOE_RSPLIT")
    lt = L.E // TP // 32
    # default verified on device only at B = 1 (moe_ab1: test_moe_ffn PASS); other B opt in via NEMO_MOE_RSPLIT
    n = int(env) if env else (4 if B == 1 else 1)
    while lt % n:
        n -= 1
    return n
ROUTE = 128  # route record bytes
NW = 16  # default expert workers (2 per DRAM bank; 4 per bank = 32 workers also supported)
NC = 8  # default number of combine cores (24 / NC latent tiles each; any divisor of 24 with S % (24 / NC) == 0)
# cb_w tiles: NEMO_MOE_WRING x 96 bfp8 tiles (experts of 2 units; 2 x that many at 4 workers per bank). With 2 the
# reader can issue expert i only once compute has popped expert i-2, so at B=1 reads and compute (~3.25 us each per
# expert) alternate instead of overlapping (experts phase 42 us vs a 32.6 us floor); 3 keeps two reads in flight.
W_RING = int(os.environ.get("NEMO_MOE_WRING", "3")) * 96


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def grid_cores(mesh):
    g = mesh.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]


class MoEResident:
    """Model-lifetime L1 landings (one shard on every grid core, same address everywhere) and global semaphores of
    the MoE decode roles, for one batch size and one RED core. Allocate once per mesh, before any program."""

    NAMES = ("logits", "x", "cand", "routes", "acc", "stats")

    def __init__(self, mesh, batch, red_core, mode=None):
        from ..fused.resident import LANDING_MODE

        self.mesh, self.B, self.red = mesh, batch, red_core
        mode = mode or LANDING_MODE
        self.resident = mode == "resident"
        # mode="routes": only the routes landing as a grid tensor (host-readable, e.g. the B=16 route dump), the other
        # landings stay program landings (L1 contract); routes are written on-chip only (no handshake change)
        self.routes_only = mode == "routes"
        self.R, self.RT = rows_for(batch)
        self.TP = int(mesh.shape[1])
        self.EPC, self.S = L.E // self.TP, 24 // self.TP
        self.LT = self.EPC // 32
        self.tb32, self.tb16 = tile_bytes(ttnn.float32, self.R), tile_bytes(ttnn.bfloat16, self.R)
        R, RT, TP, B = self.R, self.RT, self.TP, batch
        self.ag = tail_ag(R, RT, TP)  # acc landing: TP whole 24-tile planes (all-gather tail) instead of TP slices
        sizes = {"logits": 2 * RT * self.LT * self.tb32, "x": RT * 24 * self.tb16, "cand": TP * B * NSUB_MAX * REC,
                 "routes": B * ROUTE, "acc": TP * RT * (24 if self.ag else self.S) * self.tb32,
                 "stats": TP * RT * self.tb32}
        self.sizes = sizes
        self.cores = grid_cores(mesh)
        self.t, self.rows = {}, {}
        for n in (self.NAMES if self.resident else ("routes",) if self.routes_only else ()):
            rows = (sizes[n] + 127) // 128
            shard = ttnn.ShardSpec(crs(self.cores), [rows, 32], ttnn.ShardOrientation.ROW_MAJOR)
            mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
            self.t[n] = ttnn.allocate_tensor_on_device(ttnn.Shape([rows * len(self.cores), 32]), ttnn.uint32,
                                                       ttnn.ROW_MAJOR_LAYOUT, mesh, mc)
            self.rows[n] = rows
        self.gsem_h = {n: ttnn.create_global_semaphore(mesh, crs([red_core]), 0) for n in ("cand", "x", "acc", "stats")}
        self.gsem = {n: int(ttnn.get_global_semaphore_address(s)) for n, s in self.gsem_h.items()}
        if not self.resident:  # entry handshake semaphore on the RED core (the only cross-chip writer)
            from ..fused.resident import entry_sem

            self.entry = entry_sem(mesh, [red_core])

    def addr(self, name):
        assert self.resident or (self.routes_only and name == "routes"), "program landings: use MoEDecode.addr"
        return self.t[name].buffer_address()

    # ---- producer geometry for the framework's Dests
    def logits_off(self, n, rt):
        """J_gate output tile n (0..LT-1, this chip's experts) of row tile rt -> byte offset in the logits landing."""
        return (rt * self.LT + n) * self.tb32

    def x_off(self, rank, n, rt):
        """J_down output tile n (0..S-1) of chip `rank`, row tile rt -> byte offset in the x landing."""
        return (rt * 24 + rank * self.S + n) * self.tb16

    # ---- host access (tests)
    def write(self, name, per_chip):
        """per_chip: list (one per chip) of uint8 tensors (<= landing bytes): written to every core's shard."""
        nc, rows = len(self.cores), self.rows[name]
        parts = []
        for b in per_chip:
            buf = torch.zeros(rows * 128, dtype=torch.uint8)
            buf[: b.numel()] = b.reshape(-1)
            parts.append(buf.view(torch.int32).reshape(rows, 32).repeat(nc, 1))
        host = ttnn.from_torch(torch.cat(parts), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                               mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))
        ttnn.copy_host_to_device_tensor(host, self.t[name])

    def read(self, name, core):
        """uint8 bytes of `core`'s shard, per chip."""
        g = self.mesh.compute_with_storage_grid_size()
        k = core.y * g.x + core.x
        rows = self.rows[name]
        out = []
        for t in ttnn.get_device_tensors(self.t[name]):
            a = ttnn.to_torch(t).to(torch.int32)
            out.append(a[k * rows:(k + 1) * rows].contiguous().view(torch.uint8).reshape(-1))
        return out


class MoEDecodeWeights:
    """Per-block device data of the decode stage: the routed experts (layout.py, one DRAM copy per chip, shared with
    prefill) and a small per-chip constants page (router bias of the chip's experts | routed_expert_norm gamma slice)."""

    def __init__(self, mesh, block, experts=None, fmt="bfp8"):
        from .. import ckpt
        from ..common import heartbeat

        TP = int(mesh.shape[1])
        self.fmt = fmt
        if experts is None:
            with heartbeat(f"upload experts b{block.idx}", every=30):
                rows = torch.cat([L.load_chip_rows(block.idx, c, fmt) for c in range(TP)], dim=0)
                experts = ttnn.from_torch(rows.view(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                          mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
                experts = ttnn.to_device(experts, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.experts = experts
        pre = ckpt.sub(block, "ffn")
        self.bias = ckpt.vec(pre + "router_biases").float()
        self.gamma = ckpt.vec(pre + "routed_expert_norm.weight").float()
        self.mesh, self.TP = mesh, TP
        self._consts = {}

    def consts(self, R):
        """Per-chip DRAM page of the decode constants, pre-expanded to [R,32] fp32 tiles (rows equal):
        router bias of the chip's EPC experts (EPC/32 tiles) | routed_expert_norm gamma slice (S tiles at gamma_off(R))."""
        if R not in self._consts:
            TP = self.TP
            EPC, S = L.E // TP, 24 // TP

            def tiles(v):  # [n*32] -> n [R,32] tiles, element (r, c) at (c >> 4) * R * 16 + r * 16 + (c & 15)
                t = v.reshape(-1, 2, 1, 16).expand(-1, 2, R, 16)
                return t.reshape(-1)
            rows = [torch.cat([tiles(self.bias[c * EPC:(c + 1) * EPC]),
                               tiles(self.gamma[c * S * 32:(c + 1) * S * 32])]).reshape(1, -1) for c in range(TP)]
            self._consts[R] = ttnn.from_torch(torch.cat(rows), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                              device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                              mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))
        return self._consts[R]

    def gamma_off(self, R):
        return (L.E // self.TP) * R * 4


def rect_dests(mesh, cores, addr, sem):
    """Dests covering `cores` with few rectangles (one multicast each; single cores unicast)."""
    out = []
    for x0, x1, y0, y1 in rects(cores):
        ax, ay = noc_xy(mesh, ttnn.CoreCoord(x0, y0))
        bx, by = noc_xy(mesh, ttnn.CoreCoord(x1, y1))
        n = (x1 - x0 + 1) * (y1 - y0 + 1)
        out.append(Dest(1 if n > 1 else 0, ax, ay, bx, by, addr, sem, n))
    return out


def bbox_cores(cores):
    xs, ys = [c.x for c in cores], [c.y for c in cores]
    return [ttnn.CoreCoord(x, y) for y in range(min(ys), max(ys) + 1) for x in range(min(xs), max(xs) + 1)]


def bbox_dest(mesh, cores, addr, sem, src):
    """ONE multicast over the bounding box of `cores` (the landing is a grid tensor and `sem` must be allocated on the
    whole box), with loopback when the source core `src` lies inside it."""
    box = bbox_cores(cores)
    x0, y0 = min(c.x for c in box), min(c.y for c in box)
    x1, y1 = max(c.x for c in box), max(c.y for c in box)
    ax, ay = noc_xy(mesh, ttnn.CoreCoord(x0, y0))
    bx, by = noc_xy(mesh, ttnn.CoreCoord(x1, y1))
    inside = x0 <= src.x <= x1 and y0 <= src.y <= y1
    if len(box) == 1:
        return Dest(0, ax, ay, ax, ay, addr, sem, 1)
    return Dest(1, ax, ay, bx, by, addr, sem, len(box), 1 if inside else 0)


OP_END, OP_WAIT, OP_GWAIT, OP_SEND, OP_DEST, OP_PUSH, OP_WAITCB, OP_CONST, OP_ANNOUNCE, OP_ENTRY, OP_SIGNAL = range(11)


class MoEDecode:
    """The MoE decode stage of one block on its cores (adds its roles to `prog`).

    router_cores: B * NSUB cores (core k <-> token k // NSUB, sub-router k % NSUB; best as one rectangle);
    expert_cores: [(bank, core)] x 16 (2 per bank,
    tt/fused/streamer.py dram_bank_cores(mesh, 2)); combine_cores: 8; red core: res.red.
    logits_count(chip, core) / x_count(chip, core): semaphore increments the framework's J_gate / J_down Dests make
    on a router core / the red core. up_act_dest(chip) -> Dest: the J_up input landing (rn slice [RT][S] bf16, written
    row tile by row tile at Dest.row_stride, then one increment). pos_addr: DRAM int32 [B] (pos < 0 = inactive), 0 =
    all active. sem_logits / sem_x: the semaphore ids the framework's Dests must raise.
    """

    def __init__(self, prog, res: MoEResident, w: MoEDecodeWeights, *, router_cores, expert_cores, combine_cores,
                 logits_count, x_count, up_act_dest, pos_addr=0, link=0, name="moe", hifi=False, gate_parts=1):
        mesh = prog.mesh
        self.prog, self.res, self.w = prog, res, w
        R, RT, B, TP, S, EPC, LT = res.R, res.RT, res.B, res.TP, res.S, res.EPC, res.LT
        tb32, tb16 = res.tb32, res.tb16
        NCc = len(combine_cores)
        CT = 24 // NCc
        NWc = len(expert_cores)
        NSUB = self.NSUB = len(router_cores) // B
        assert len(router_cores) == B * NSUB and LT % NSUB == 0 and NWc in (16, 32) and 24 % NCc == 0 \
            and S % CT == 0, \
            "combine cores: a divisor of 24 whose tiles per core do not straddle a chip slice"
        self.NC, self.CT = NCc, CT
        red = res.red
        self.router_cores, self.combine_cores = list(router_cores), list(combine_cores)
        self.expert_cores = [c for _, c in expert_cores]
        allc = self.router_cores + self.expert_cores + self.combine_cores + [red]
        assert len({(c.x, c.y) for c in allc}) == len(allc), "MoE role cores overlap"
        rx, ry = noc_xy(mesh, red)
        ex, rt_c, cc = self.expert_cores, self.router_cores, self.combine_cores
        n = name

        # ---- semaphores
        self.sem_logits = s_logits = prog.sem(f"{n}.logits", rt_c)
        s_cand = prog.sem(f"{n}.cand", rt_c)
        s_cand_red = prog.sem(f"{n}.cand_red", [red])
        ebox = bbox_cores(ex)  # routes and x reach the experts as one multicast over their bounding box
        s_routes = prog.sem(f"{n}.routes", ebox)
        self.sem_x = s_x_red = prog.sem(f"{n}.x_red", [red])
        s_x = prog.sem(f"{n}.x", ebox)
        s_part = prog.sem(f"{n}.part", cc)
        s_rlead = prog.sem(f"{n}.rlead", cc[:1])  # + 1 per router route record on the lead combine core
        s_acc_local = prog.sem(f"{n}.acc_local", [red])
        s_accout = prog.sem(f"{n}.accout", [red])
        s_xgo = prog.sem(f"{n}.xgo", [red]) if RED_XAFTER else None  # RED NCRISC -> BRISC: all candidates in
        s_entry = prog.sem(f"{n}.entry", [red])  # RED NCRISC -> BRISC: peers entered (entry handshake)

        # ---- landings: program landings (static CBs at host-known addresses) or the resident tensors
        f32, bf16, u32 = ttnn.float32, ttnn.bfloat16, ttnn.uint32
        T = (R, 32)
        self._addr, land_cb = {}, {}
        GP = self.gate_parts = gate_parts  # J_gate partial planes (K-split), summed by the routers
        assert GP in (1, 2, 4) and (not res.resident or GP <= 2)
        self.logits_plane = RT * LT * tb32  # bytes between partial planes: partial p of tile n, row tile rt at
        # addr("logits") + res.logits_off(n, rt) + p * logits_plane; logits_count must count every partial
        AG = self.ag = res.ag
        NG = 24 // 8  # all-gather tail: [8,32] views of a chip's 24 [1,32] latent tiles
        lspec = {"logits": (rt_c, f32, GP * RT * LT, T, None), "x": (ex, bf16, RT * 24, T, None),
                 "cand": ((), u32, TP * B * NSUB, (32, 32), REC), "routes": ((), u32, B, (32, 32), ROUTE),
                 "acc": ([red], f32, TP * NG, (8, 32), None) if AG else ([red], f32, TP * RT * S, T, None),
                 "stats": ([red], f32, TP * RT, T, None)}
        for k, (cons, dt, pages, tl, page) in lspec.items():
            if res.resident or (res.routes_only and k == "routes"):
                self._addr[k] = res.addr(k)
                if cons:
                    land_cb[k] = prog.cb(f"{n}.{k}", cons, dt, pages, tile=tl, tensor=res.t[k])
            else:
                land_cb[k], self._addr[k] = prog.landing(f"{n}.{k}", dt, pages, tile=tl, page=page, consumers=cons)
        cb_logit = land_cb["logits"]
        cb_bias = prog.cb(f"{n}.bias", rt_c, f32, LT, tile=T)
        cb_p = prog.cb(f"{n}.p", rt_c, f32, LT, tile=T)
        cb_key = prog.cb(f"{n}.key", rt_c, f32, LT, tile=T)
        cb_rscr = prog.cb(f"{n}.rscr", rt_c, u32, 1, page=4096)
        cb_part = prog.cb(f"{n}.part", ex + cc, f32, NWc * RT * CT + int(COMB_EARLY), tile=T)  # + flags page
        assert not COMB_EARLY or tb32 >= 4 * NWc, "one flag word per worker in the page after the partials"
        cb_x = land_cb["x"]
        cb_w = prog.cb(f"{n}.w", ex, ttnn.bfloat8_b, W_RING)
        cb_wt = prog.cb(f"{n}.wt", ex, f32, 4 * RT)  # WT_SLOTS (moe_expert_role.cpp) experts
        cb_a = prog.cb(f"{n}.a", ex, bf16, 2 * 2 * RT, tile=T)
        cb_y = prog.cb(f"{n}.y", ex, f32, RT * 24, tile=T)
        cb_ctl = prog.cb(f"{n}.ctl", ex, u32, 8, page=128)
        cb_escr = prog.cb(f"{n}.escr", ex, u32, 1, page=8192)
        cb_out = prog.cb(f"{n}.cout", cc, f32, RT * CT, tile=T)
        cb_accout = prog.cb(f"{n}.accout", [red] + cc, f32, TP * RT * S, tile=T)
        cb_acc, cb_stats = land_cb["acc"], land_cb["stats"]
        cb_gamma = prog.cb(f"{n}.gamma", [red], f32, S, tile=T)
        NJ = 24 if (RED2 and AG) else 1  # J (ones) tiles: one per K tile of the RED2 row-sum matmul
        cb_j = prog.cb(f"{n}.j", [red], bf16, NJ)
        if AG:  # s and sq of all 24 tiles: packed through the [8,32] view, read per [1,32] tile
            cb_s8, cb_s = views_cb(prog, f"{n}.s", [red], 24 * tb32, [(f32, (8, 32)), (f32, T)])
            cb_sq8, cb_sq = views_cb(prog, f"{n}.sq", [red], 24 * tb32, [(f32, (8, 32)), (f32, T)])
        else:
            cb_s = cb_s8 = prog.cb(f"{n}.s", [red], f32, RT * S, tile=T)
            cb_sq = cb_sq8 = prog.cb(f"{n}.sq", [red], f32, RT * S, tile=T)  # 1+6-bit values: exact as fp32 srcB
        cb_rs = prog.cb(f"{n}.rs", [red], f32, RT, tile=T)
        cb_rn = prog.cb(f"{n}.rn", [red], bf16, RT * S, tile=T)
        cb_go = prog.cb(f"{n}.go", [red], u32, 1, page=128)
        cb_dscr = prog.cb(f"{n}.dscr", [red], u32, 1, page=8192)
        cw = w.consts(R)
        prog.io_tensors += [w.experts, cw]

        consts = cw.buffer_address()
        routes = self.addr("routes")

        # ---- ROUTER
        def r_ncrisc(chip, core):
            return [s_logits, logits_count(chip, core), consts]

        def r_brisc(chip, core):
            t, sub = divmod(self._tok(core), NSUB)
            rank = chip[1]
            if B == 1 or ROUTE_DIRECT:  # the route straight to the experts (no relay hop)
                d = bbox_dest(mesh, ex, routes, s_routes, core)
            else:
                lx, ly = noc_xy(mesh, cc[0])
                d = Dest(0, lx, ly, lx, ly, routes, s_rlead, 1)
            return [t, sub, pos_addr, rank * EPC, self.addr("cand"), rank, rx, ry, s_cand_red, s_cand, routes, 0] \
                + d.words()

        prog.add_role(Role(
            f"{n}.router", f"{KDIR}/moe_router_role.cpp",
            {"moe_R": R, "moe_RT": RT, "moe_B": B, "moe_TP": TP, "moe_LT": LT, "moe_NSUB": NSUB, "moe_GP": GP,
             "moe_cb_logit": cb_logit,
             "moe_cb_bias": cb_bias, "moe_cb_p": cb_p, "moe_cb_key": cb_key, "moe_cb_scr": cb_rscr},
            [Variant(rt_c)], unpack_fp32_cbs=(cb_logit, cb_bias), dst_full_sync=True,
            defines=list(SFPU_DEFINES) + final2_defines(B),
            per_core={"ncrisc": r_ncrisc, "brisc": r_brisc,
                      "trisc": lambda chip, core: [self._tok(core) // NSUB // R, self._tok(core) % NSUB]}))

        # ---- EXPERT workers
        per_bank = {}
        widx = {}
        unit = {}
        for i, (b, c) in enumerate(expert_cores):
            j = per_bank.get(b, 0)
            per_bank[b] = j + 1
            widx[(c.x, c.y)] = (i, b, j)
        PB = NWc // L.BANKS
        UW = 4 // PB  # units (hidden tiles) per worker
        assert all(v == PB for v in per_bank.values()) and len(per_bank) == L.BANKS, f"{PB} workers per DRAM bank"
        stride = L.expert_stride(w.fmt)
        ubytes = L.unit_bytes(w.fmt)
        cxy = [noc_xy(mesh, c) for c in cc]

        def e_ncrisc(chip, core):
            i, b, j = widx[(core.x, core.y)]
            return [routes, s_routes, b, w.experts.buffer_address(), UW * j * ubytes, stride]

        def e_brisc(chip, core):
            i, b, j = widx[(core.x, core.y)]
            a = [routes, s_routes, s_x, i, cb_addr(cb_part), s_part]
            for x, y in cxy:
                a += [x, y]
            return a

        prog.add_role(Role(
            f"{n}.expert", f"{KDIR}/moe_expert_role.cpp",
            {"moe_R": R, "moe_RT": RT, "moe_B": B, "moe_NC": NCc, "moe_CT": CT, "moe_hifi": int(hifi), "moe_U": UW,
             "moe_cb_x": cb_x,
             "moe_cb_w": cb_w,
             "moe_cb_wt": cb_wt, "moe_cb_a": cb_a, "moe_cb_y": cb_y, "moe_cb_ctl": cb_ctl, "moe_cb_scr": cb_escr,
             "moe_w_ring": W_RING, "moe_flag_off": NWc * RT * CT * tb32,
             "moe_route_n": B if (B == 1 or ROUTE_DIRECT) else 1,
             "moe_route_nw": (2 if (FINAL2 and B == 1) else 1) * (B if (B == 1 or ROUTE_DIRECT) else 1)},
            [Variant(ex)], unpack_fp32_cbs=(cb_wt,), defines=list(SFPU_DEFINES) + PHASE_DEFINES + COMB_DEFINES + YBLOCK_DEFINES
            + UPUSH_DEFINES,
            per_core={"ncrisc": e_ncrisc, "brisc": e_brisc}))

        # ---- COMBINE
        cidx = {(c.x, c.y): k for k, c in enumerate(cc)}

        def c_brisc(chip, core):
            k = cidx[(core.x, core.y)]
            rank = chip[1]
            owner, off = (CT * k) // S, (CT * k) % S
            if AG:  # this chip's whole partial: plane [rank] of the acc landing
                dst, sem = self.addr("acc") + (rank * 24 + CT * k) * tb32, s_acc_local
            elif owner == rank:
                dst, sem = self.addr("acc") + ((rank * RT) * S + off) * tb32, s_acc_local
            else:
                dst, sem = cb_addr(cb_accout, ((owner * RT) * S + off) * tb32), s_accout
            lead = []
            if k == 0 and B > 1 and not ROUTE_DIRECT:
                lead = [B, s_rlead, routes, B * ROUTE] + bbox_dest(mesh, ex, routes, s_routes, core).words()
            return ([B] + lead[1:] if lead else [0]) + [dst, S * tb32, rx, ry, sem]

        prog.add_role(Role(
            f"{n}.combine", f"{KDIR}/moe_combine_role.cpp",
            {"moe_R": R, "moe_RT": RT, "moe_NW": NWc, "moe_CT": CT, "moe_cb_part": cb_part, "moe_cb_out": cb_out},
            [Variant(cc)], unpack_fp32_cbs=(cb_part,), dst_full_sync=True, defines=list(SFPU_DEFINES) + COMB_DEFINES,
            per_core={"ncrisc": lambda chip, core: [s_part], "brisc": c_brisc}))

        # ---- RED
        P = int(ttnn.get_tt_fabric_max_payload_size_bytes())
        g = res.gsem
        local_k = S // CT  # combine cores per chip slice

        def chunks(src, dst, nbytes):
            out = []
            for o in range(0, nbytes, P):
                out.append((src + o, min(P, nbytes - o), dst + o))
            return out

        def send_op(pk, sem, hops_fn, rng):
            a = [OP_SEND, len(pk)]
            for src, nb, dst, c in pk:
                a += [src, nb, dst, sem, hops_fn(c), rng]
            return a

        cand_b = B * NSUB * REC
        n_cand = len(chunks(0, 0, cand_b))
        x_b = S * tb16
        n_x = RT * len(chunks(0, 0, x_b))
        acc_b = S * tb32
        n_acc = RT * len(chunks(0, 0, acc_b))
        st_b = RT * tb32
        n_st = len(chunks(0, 0, st_b))

        def red_ops(chip, risc):
            rank = chip[1]
            fwd = risc == "brisc"
            rng = (TP - 1 - rank) if fwd else rank
            peers = list(range(rank + 1, TP)) if fwd else list(range(0, rank))
            mc = lambda c: 0  # noqa: E731  (line multicast)
            cand = [(s, nb, d, None) for s, nb, d in chunks(self.addr("cand") + rank * cand_b,
                                                            self.addr("cand") + rank * cand_b, cand_b)]
            xs = []
            for rt in range(RT):
                o = self.addr("x") + (rt * 24 + rank * S) * tb16
                xs += [(s, nb, d, None) for s, nb, d in chunks(o, o, x_b)]
            accs = []
            for c in peers:
                for rt in range(RT):
                    src = cb_addr(cb_accout, ((c * RT + rt) * S) * tb32)
                    dst = self.addr("acc") + ((rank * RT + rt) * S) * tb32
                    accs += [(s, nb, d, c) for s, nb, d in chunks(src, dst, acc_b)]
            so = self.addr("stats") + rank * RT * tb32
            sts = [(s, nb, d, None) for s, nb, d in chunks(so, so, st_b)]
            hop = lambda c: abs(c - rank)  # noqa: E731
            ops = []
            hs = not res.resident and TP > 1  # entry handshake (program landings receive the peers' writes)
            if hs and rng:
                ops += [OP_ANNOUNCE, rng, res.entry]
            if not fwd:
                ops += [OP_CONST, consts, w.gamma_off(R)]
            ops += [OP_WAIT, s_cand_red, B * NSUB]
            if hs and not fwd:
                ops += [OP_ENTRY, res.entry, TP - 1, OP_SIGNAL, s_entry]
            elif hs and rng:
                ops += [OP_WAIT, s_entry, 1]
            if rng:
                ops += send_op(cand, g["cand"], mc, rng)
            if not fwd:
                if TP > 1:
                    ops += [OP_GWAIT, g["cand"], (TP - 1) * n_cand]
                ds = rect_dests(mesh, rt_c, self.addr("cand"), s_cand)
                ops += [OP_DEST, self.addr("cand"), 1, TP * cand_b, len(ds)]
                for d in ds:
                    ops += d.words()
                if s_xgo is not None:
                    ops += [OP_SIGNAL, s_xgo]
            ops += [OP_WAIT, s_x_red, x_count(chip, red)]
            if fwd and rng and s_xgo is not None:
                ops += [OP_WAIT, s_xgo, 1]
            if rng:
                ops += send_op(xs, g["x"], mc, rng)
            if not fwd:
                if TP > 1:
                    ops += [OP_GWAIT, g["x"], (TP - 1) * n_x]
                ds = [bbox_dest(mesh, ex, self.addr("x"), s_x, red)]
                ops += [OP_DEST, self.addr("x"), 1, RT * 24 * tb16, len(ds)]
                for d in ds:
                    ops += d.words()
            if AG:  # this chip's whole partial plane to every peer (line multicast per direction)
                pl = self.addr("acc") + rank * 24 * tb32
                plane = [(s, nb, d, None) for s, nb, d in chunks(pl, pl, 24 * tb32)]
                ops += [OP_WAIT, s_acc_local, NCc]
                if rng:
                    ops += send_op(plane, g["acc"], mc, rng)
                if not fwd:
                    ops += [OP_GWAIT, g["acc"], (TP - 1) * len(plane)]
                    ops += [OP_PUSH, cb_acc, TP * NG]
            else:
                if TP > 1:
                    ops += [OP_WAIT, s_accout, NCc - local_k]
                if accs:
                    ops += send_op(accs, g["acc"], hop, 0)
                if not fwd:
                    ops += [OP_WAIT, s_acc_local, local_k]
                    if TP > 1:
                        ops += [OP_GWAIT, g["acc"], (TP - 1) * n_acc]
                    ops += [OP_PUSH, cb_acc, TP * RT * S]
                ops += [OP_WAITCB, cb_stats, TP * RT]
                if rng:
                    ops += send_op(sts, g["stats"], mc, rng)
                if not fwd:
                    if TP > 1:
                        ops += [OP_GWAIT, g["stats"], (TP - 1) * n_st]
                    ops += [OP_PUSH, cb_go, 1]
            if fwd:
                d = up_act_dest(chip)
                ops += [OP_WAITCB, cb_rn, RT * S, OP_DEST, cb_addr(cb_rn), RT, S * tb16, 1] + d.words()
            ops += [OP_END]
            hdr = [0, rx, ry]
            if rng:
                hdr[0] = len(hdr) + len(ops)
            return hdr + ops

        from ..fused.mesh import line

        def fabric(chip, seed):
            r = chip[1]
            out = {"ncrisc": {}, "brisc": {}}
            if TP < 2:
                return out
            geo = line(mesh)
            key = (red.x, red.y)
            if r + 1 < TP:
                out["brisc"][key] = ttnn.setup_fabric_connection(mesh, geo.nodes[r], geo.nodes[r + 1], link, seed, red)
            if r > 0:
                out["ncrisc"][key] = ttnn.setup_fabric_connection(mesh, geo.nodes[r], geo.nodes[r - 1], link, seed, red)
            return out

        from .. import ckpt

        prog.add_role(Role(
            f"{n}.red", f"{KDIR}/moe_red_role.cpp",
            {"moe_R": R, "moe_RT": RT, "moe_TP": TP, "moe_S": S, "moe_AG": int(AG), "moe_cb_s8": cb_s8,
             "moe_cb_sq8": cb_sq8, "moe_cb_acc": cb_acc, "moe_cb_stats": cb_stats,
             "moe_cb_gamma": cb_gamma, "moe_cb_j": cb_j, "moe_cb_s": cb_s, "moe_cb_sq": cb_sq, "moe_cb_rs": cb_rs,
             "moe_cb_rn": cb_rn, "moe_cb_go": cb_go, "moe_cb_scr": cb_dscr, "moe_NJ": NJ},
            [Variant([red])], unpack_fp32_cbs=(cb_acc, cb_stats, cb_s, cb_rs, cb_gamma), dst_full_sync=True,
            defines=list(SFPU_DEFINES) + ([("MOE_RED2", "1")] if NJ > 1 else []),
            per_core={"ncrisc": lambda chip, core: red_ops(chip, "ncrisc"),
                      "brisc": lambda chip, core: red_ops(chip, "brisc"),
                      "trisc": lambda chip, core: [chip[1], f32_bits(1.0 / L.LATENT), f32_bits(ckpt.EPS)]},
            fabric=fabric))
        for k in res.t:
            prog.io_tensors.append(res.t[k])

    def addr(self, name):
        """L1 address of landing `name` (logits, x, cand, routes, acc, stats) in this program (same on every core)."""
        return self._addr[name]

    def _tok(self, core):
        for t, c in enumerate(self.router_cores):
            if (c.x, c.y) == (core.x, core.y):
                return t
        raise KeyError(core)
