# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MLP half of a Hy4-preview decoder layer for 8 token rows as ONE program on the 8x4 mesh (PLAN.md has the
plan, the cores and the wait graph; this builds it).

    root chip, 16 site cores   iHC pass (fused/ihc_site): post of the sublayer before (optional) + pre of the MLP
                               site, the RMSNorm on the same cores, the result x [8, 6144] BF16 to the sender
    X1'                        the root's sender -> every chip's hub x buffer (fused/layer_common/transport.py)
    every chip                 the MoE piece as it is (fused/moe RoutedExperts with the router on the chip): its
                               1/32 share of the union's experts and of the shared expert, streamed from DRAM
    X6                         the 32 partial outputs summed to the root in two stages; the sum F [8, 6144] BF16 lands
                               in the site cores' F tensor
    (the next program)         its leading iHC pass does the post of this F; `post_program` is that pass alone

Pieces and what is adapted here, without editing them:
  fused/moe      two RoutedExperts: one for 31 chips (mode "rect", 6 gate|up and 4 down cores per bank) and one for
                 the root (4 gate|up cores per bank; its hub, finishers and router cores moved so that the site fits),
                 sharing the hub's tensors. The hub kernel is replaced by kernels/mlp_hub.cpp, which includes the
                 piece's hub_router.cpp. The cores' constants and the router's bias are written here with a
                 replicating mesh mapper; the weight streams are one mesh tensor with a shard per chip.
  fused/ihc_site IhcSite.program(norm_out=...) on the root: 16 cores as 2 columns x 8 rows, CB ids from 32.
  fused/collective  its sender kernel through layer_common.sender (explicit ops).

State (2026-11-19, board): runs on all 32 chips with checkpoint weights of layers 1 to 5 (PLAN.md section 10 has the
numbers and the logs): 188 / 204 / 244 / 276 / 302 us per call traced for unions of 8 / 16 / 32 / 48 / 64 experts
against 1752 us for the ttnn form of the same stages; picks as a host router's on 223 of 224 rows (one near tie);
F against exact arithmetic on the BFP4 weights PCC 0.99998, gain 0.986 to 0.988 (LoFi custom_mm), against the
reference PCC 0.9917 to 0.9991 (the BFP4 format's own). Layer 0's dense FFN (dense=True) passes one step on 32 chips
(F against the reference PCC 0.99997, gain 0.988); its latency is not measured. Not built: the post-mix of this
program's F inside the same program (it is the next program's leading pass, post_program here).

A second expert layout, off by default (MlpLayer(split="tp8g4"), PLAN.md section 15): "8 chips per group". The 4
mesh columns are 4 groups; group g owns the routed experts [64 g, 64 g + 64) and each of its 8 chips holds a 1/8
slice (P 8) of each of them; the shared expert lives on one group (fused/moe/prepare.py GROUP_SHARED). Every chip
runs the same router over all 256 experts and builds the union of ITS group's picks only (hub_router.cpp's
expert_base / expert_count, compile-time arguments set per chip here); a chip whose group nobody picked delivers a
zero partial. No kernel differs from the default layout's in text; the sum over the 32 partials is the same F.

Precision: the iHC pass and the norm are fp32 (SFPU); x travels as BF16; the MoE piece's matmuls are custom_mm at LoFi
on BFP4 weights (two BFP4 terms for the shared expert); the partial outputs are BF16, summed in Float32 and rounded
to BF16 once per reduce stage; F is BF16.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

import ttnn
from models.experimental.hy4_preview.fused.ihc_site.op import IhcSite, NormOut, SiteRef
from models.experimental.hy4_preview.fused.ihc_site import layout as ihc_layout
from models.experimental.hy4_preview.fused.layer_common import transport as tp
from models.experimental.hy4_preview.fused.layer_mlp import site_fetch as sf
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe import prepare
from models.experimental.hy4_preview.fused.moe import program as moe
from models.experimental.hy4_preview.reference.ihc import IHCConfig

KERNEL_DIR = Path(__file__).parent / "kernels"
E = 256
DENSE_SLICES = 9  # layer 0's FFN: 18432 intermediate channels as 9 slices of 2048
HIDDEN = L.HIDDEN
PAYLOAD = 2 * L.ROWS * HIDDEN  # [8, 6144] BF16

# Cores (PLAN.md section 2). The MoE piece's rectangular placement leaves (5, 6..8), (6, 8), (6, 9) free.
SENDER = (6, 9)
# HY4_MLP_LINK2=1 (MlpLayer.link2; off by default; the arena form with 8 reduce cores a head): the reduce X6 over the
# fabric's TWO links (fused/layer_common Transport.set_plane2): every chip but the root runs the collective's sender
# a second time, on SENDER2 with link 1 (the first holds link 0 only), half of the parts each; its staging is the
# same range of ITS copy of the arena. (6, 8) is free in this program on every chip but the root (there it is a
# reduce core, and the root has no second sender); it is the attention's sender core, whose arena copy holds X1's /
# X5's staging in that range: scratch between programs (P1 / P2 write it before they read it).
SENDER2 = (6, 8)
# HY4_MLP_LINK2=2: also the broadcast X1' over the two links (Transport.set_x_plane2): the ROOT runs the collective's
# sender a second time, on X_SENDER2 with link 1, for the second half of x (the site's cores 8..15 stage their
# shards there, site core 0 adds both ready bits: fused/ihc_site NormOut.sender2), and every hub waits for two
# counts (mlp_hub.cpp HY4L_X_PARTS). (0, 5) is an idle gate|up core of the MoE piece's placement (one of the cores
# a head's reduce takes); on the root it then runs no MoE kernel (_kernel_cores). Its staging: the same range of
# its arena copy (a row reader's core in the attention's P2: no role of its own there).
X_SENDER2 = (0, 5)
# The reduce cores of a head: HY4_MLP_REDUCE=4 the half as it was (4 cores, a part of the payload is 12 tiles);
# 8 (default since 2026-11-26: the transport alone 62.1 -> 53.0 us, log g50m_xfer_lat): the two rows of the first side that no DRAM bank owns (the MoE piece's idle gate|up and down cores
# there run nothing on a head: _kernel_cores), a 4 x 2 rectangle, and on the root the four cores the site leaves
# free beside the column it had. A part is then 6 tiles, so both stage sums and every landing halve. The sets of the
# heads and of the root share no core (fused/model checks that the MLP half's cores are distinct).
REDUCE_SETS = {  # reduce cores: (of a head, of the root)
    4: ([(5, 6), (5, 7), (5, 8), (6, 8)], [(4, 6), (4, 7), (4, 8), (4, 9)]),
    8: (
        [(x, y) for y in (5, 6) for x in (0, 1, 2, 3)],
        [(4, 6), (4, 7), (4, 8), (4, 9), (5, 8), (6, 8), (11, 8), (11, 9)],
    ),
}
REDUCE_CORES = int(os.environ.get("HY4_MLP_REDUCE", "8"))
REDUCE, ROOT_REDUCE = REDUCE_SETS[REDUCE_CORES]
# HY4_MLP_PAIR_SUM=1 / 0: the reduce cores sum their landings two slots at a time through the FPU
# (fused/layer_common Transport(pair_sum=True)) / slot by slot in the SFPU, as it was. Unset: ON, at 8 and at 16
# rows (since 2026-11-26, round 4; before: off at 8 rows). Measured on 32 chips (logs g50m_r16_lat,
# g50m_r16_pair_lat): 8 rows, union 48: 194.2 -> 186.1 us; 16 rows, 8 users x 2, union 83: 313.5 -> 297.5; the
# 78-layer step's replay 34.80 -> 34.17 ms (g50_hs_L78_mlp, g50m_hs_L78_pair). F is then not the host's Float32 sum
# bit for bit: 6 to 8 % of its elements differ, three quarters of those by one BFloat16 step, rms 1.0e-3 of F's
# (one more rounding's worth); against exact arithmetic on the BFP4 weights F stays at pcc 1.00000. Tokens of the
# 6-layer DecodeModel against the goldens: prompt 31 216 -> 224 of 256, prompt 3000 48 of 48 both ways
# (g50m_dm6_P31_r3 / _pair, g50m_dm6_P3000_after / _pair). HY4_MLP_PAIR_SUM=0: the sums as they were.
PAIR_SUM = {"1": True, "0": False}.get(os.environ.get("HY4_MLP_PAIR_SUM", ""))
# us the root's router cores wait after the launch before they prefetch the router's weights (the site fetches its fn
# pages from DRAM first: with 0 the site took 43 us instead of 33; 16 is the shortest of 0 / 10 / 16 / 22 / 28 that
# gives the 33 back, log g50m_root_delay). HY4_MLP_ROOT_DELAY_US.
# In the 6-layer model (the site with a real post-mix and the site chain's tail fetch; g50r_map_L6_aps / _d8 / _d24 /
# _d32): with 8 / 16 / 24 / 32 us the site takes 39 / 40 / 36 / 35 us, X1' 12.9 / 13.1 / 13.8 / 16.3 and the 6-layer
# step 3.067 / 3.070 / 3.054 / 3.060 ms: 24 since 2026-11-26 round two (16 before).
ROOT_PREFETCH_DELAY = int(float(os.environ.get("HY4_MLP_ROOT_DELAY_US", "24")) * 1350)
# (16 rows: the root's TWO sites fetch at the launch; of 8 / 16 / 24 / 32 us the site takes 51.2 / 51.4 / 41.7 / 42.4
# us and the half 298.0 / 297.9 / 288.7 / 290.1, log g50m_r16_pair_layers: 24 unless the variable says otherwise)
ROOT_PREFETCH_DELAY16 = int(float(os.environ.get("HY4_MLP_ROOT_DELAY_US", "24")) * 1350)


# HY4_MLP_SITE_RESIDENT=1 (MlpLayer(site_resident=True); 8 rows): the root's site reads its data (constants, norm
# weight, fn^T) as L1 data that a fetch in an EARLIER program left in the site cores' program-buffer space
# (site_fetch.py), instead of fetching them at its start. Off unless set for a layer of its own: the caller must run
# that fetch (MlpLayer.fetch_program for a program of its own). fused/model's Stack asks for it by argument (its
# fetch rides in P2) unless HY4_MLP_SITE_RESIDENT=0.
SITE_RESIDENT_DEFAULT = os.environ.get("HY4_MLP_SITE_RESIDENT", "0") == "1"
# (on since 2026-11-26 17:50 UTC: the root alone and 32 chips with the half's own checks, g50x_he_solo / g50x_he_first;
# the 6-layer model: router phase 29.1 to 30.1 -> 26.3 to 27.1 us, the step 2.804 -> 2.787 ms, g50x_map_L6_he_ring24;
# golden prompts 31 and 3000 as before, g50x_dm6_P31_res / g50x_dm6_P3000_res. HY4_MLP_HUB_EARLY=0: as it was)
HUB_EARLY_DEFAULT = os.environ.get("HY4_MLP_HUB_EARLY", "1") != "0"
# us the fetch of the NEXT attention site (into the chain's arena range, by the root's reduce cores: what the site
# reader's tail did) waits after the launch. HY4_MLP_CHAIN_HOLD_US.
CHAIN_HOLD_US = float(os.environ.get("HY4_MLP_CHAIN_HOLD_US", "0"))


def moe_defaults(arena: bool) -> dict:
    """The time options a MoE MlpLayer is built with (fused/moe RoutedExperts) unless the caller's ``moe_kwargs`` say
    otherwise. Since 2026-11-26 the set measured on 32 chips (245.0 -> 215.6 us at a union of 48, 262.6 -> 196.3 with
    an idle row masked out; goal50 log g50m_lat_full), each switch with an environment variable:

        HY4_MLP_OPTS=base            none of them: the half as it was (also 4 reduce cores needs HY4_MLP_REDUCE=4)
        HY4_MLP_ROW_MASK=0|1         row_mask: MlpLayer.set_rows(mask); every row decodes until it is called
        HY4_MLP_RELAY=0|1            fin_count="relay": the hub is the only multicaster of activation tiles
        HY4_MLP_ROUTER_MM=matmul|hifi4_plain
        HY4_MLP_ROUTER_PREFETCH=<K tiles, 0 = off>   default 128 in the arena form (the form fused/model runs), 0 in
                                     the form with tensors of its own: its L1 has no room for the weight ring.
                                     (144 is 3,200 B over L1 on a router core in the 78-layer model: 576,640 B of
                                     tensors there, and the ring makes the router core the largest buffer set)
        HY4_MLP_ROUTER_ROWS=0|1      the top 8 of row r on router core r
        HY4_MLP_ROUTER_CUT2=0|1      both data-movement RISCs of a router core cut (needs ROUTER_ROWS)
        HY4_MLP_SCALE_EARLY=0|1      a finisher builds its next slot's scale tile as soon as there is room
        HY4_MLP_HUB_GO=atomic|write  the router cores' start word and the release as multicast writes behind the data
        HY4_MLP_ROUTER_SCAN=0|1      a router core finishes its row from all 256 scores (needs ROUTER_CUT2)
        HY4_MLP_ROLE_BUFFERS=0|1     (default 0 at 8 rows; always on at 16) x, the activation buffer and the partial
                                     buffer each on the cores that read it: the largest buffer set of a chip 826,752
                                     -> 376,192 B at 8 rows. Needs RELAY; a head's reduce cores are then REDUCE16.
    HY4_MLP_ROOT_DELAY_US and HY4_MLP_REDUCE (module constants above) are the other two."""
    if os.environ.get("HY4_MLP_OPTS", "full") == "base":
        return {}
    flag = lambda name, default: os.environ.get(name, "1" if default else "0") == "1"
    out = dict(
        row_mask=flag("HY4_MLP_ROW_MASK", True),
        fin_count="relay" if flag("HY4_MLP_RELAY", True) else "atomic",
        router_mm=os.environ.get("HY4_MLP_ROUTER_MM", "hifi4_plain"),
        router_prefetch=int(os.environ.get("HY4_MLP_ROUTER_PREFETCH", "128" if arena else "0")),
        router_rows=flag("HY4_MLP_ROUTER_ROWS", True),
        fin_scale_early=flag("HY4_MLP_SCALE_EARLY", SCALE_EARLY_DEFAULT),
    )
    out["router_cut2"] = out["router_rows"] and flag("HY4_MLP_ROUTER_CUT2", True)
    out["hub_go"] = os.environ.get("HY4_MLP_HUB_GO", HUB_GO_DEFAULT)
    out["router_scan"] = out["router_cut2"] and flag("HY4_MLP_ROUTER_SCAN", ROUTER_SCAN_DEFAULT)
    if flag("HY4_MLP_ROLE_BUFFERS", False):
        out["role_buffers"] = True
    # HY4_MLP2_PLAIN_EARLY=1 (goal50/mlp2; off by default): fused/moe RoutedExperts(plain_early=True): on the shared
    # expert's group the plain slot is the union's first slot, streamed from the launch and computed (gate|up) as
    # soon as x is on the chip, before the router has released the expert cores.
    if flag("HY4_MLP2_PLAIN_EARLY", False):
        out["plain_early"] = True
    # HY4_MLP2_PRE=<N> (goal50/mlp2; 0 = off, at most 6): RoutedExperts(pre_slots=N): on every chip the union's first
    # N slots are fixed before the router runs (the plain slot where there is one, then guessed experts of the
    # chip's group); their gate|up partial sums are computed between x's arrival and the release. The guesses of a
    # layer: the most picked experts of each group in HY4_MLP2_PRE_TABLE (a torch file: [layers + 1, 256] pick counts
    # by checkpoint layer number), else the group's first experts.
    if int(os.environ.get("HY4_MLP2_PRE", "0")):
        out["pre_slots"] = int(os.environ["HY4_MLP2_PRE"])
    return out


_PRE_TABLES = {}


def pre_guesses(layer, groups=4, table=None):
    """[groups][E / groups]: the local expert ids of each group, most picked first, for checkpoint layer ``layer``
    (HY4_MLP2_PRE_TABLE or ``table``: pick counts [layers + 1, 256]); None without a table or for a layer it lacks."""
    path = table or os.environ.get("HY4_MLP2_PRE_TABLE")
    if not path or not isinstance(layer, int):  # (a layer of another kind: the MTP layer's key)
        return None
    if path not in _PRE_TABLES:
        _PRE_TABLES[path] = torch.load(path).float()
    counts = _PRE_TABLES[path]
    if not 0 <= int(layer) < counts.shape[0] or float(counts[int(layer)].sum()) == 0:
        return None
    per = E // groups
    return [torch.argsort(-counts[int(layer), g * per : (g + 1) * per], stable=True).tolist() for g in range(groups)]


SCALE_EARLY_DEFAULT = False
HUB_GO_DEFAULT = "atomic"
ROUTER_SCAN_DEFAULT = True
ROOT_FINISHERS = [(4, y) for y in range(6)]
ROOT_ROUTER = [(11, y) for y in range(8)]
SITE = dict(num_cores=16, origin=(5, 0), per_row=2, cb_base=32)
# ---- 16 token rows a pass (MlpLayer(rows=16)) ----------------------------------------------------------------------
# x, the chips' partials and F are [16, 6144] BF16 as [16, 32] row tiles (196,608 B): what the root's two sites write
# (fused/ihc_site NormOut(block=, blocks=2)) and what the attention half's 16-row programs read and leave.
ROWS16 = 2 * L.ROWS
PAYLOAD16 = 2 * ROWS16 * HIDDEN
# The root's second site (token rows 8..15), side by side with the first: the cores the attention half's P1 gives it
# (layer_attn/program.py SITE2: its rows live in the arena on these cores for the whole step, so the MLP program's
# second site must be on them too). Four of the root's MoE rows are there (rows 4 and 7 of the first side are working
# rows of two DRAM banks, rows 5 and 6 idle): the working cores move to the idle rows of the second side (_root_moves).
SITE2 = dict(num_cores=16, origin=(0, 4), per_row=4, cb_base=32)
# A head's reduce cores at 16 rows: 8 cores that are in no down column (the relay's multicasts of activation tiles
# cover the down columns' rectangles, idle cores included: fused/moe role_buffers) and run nothing else on a head:
# the idle gate|up cores of the first side and two free cores. The root's are ROOT_REDUCE as at 8 rows (the root has
# no other free core at 16 rows: 32 site cores). A part is 24,576 B (12 tiles), as with 4 reduce cores at 8 rows.
REDUCE16 = [(0, 5), (1, 5), (2, 5), (0, 6), (1, 6), (2, 6), (5, 6), (5, 7)]
ARENA16 = {"staging": 0, "landing1": 0, "landing2": 4 * (PAYLOAD16 // 8)}
ARENA16_HUB_X, ARENA16_HUB_OUT = 0, PAYLOAD16
ARENA16_BYTES = 2 * PAYLOAD16
# MlpLayer(arena=True): ONE L1 tensor over the whole worker grid whose ranges each core uses for its own role, the
# ranges fused/model gives this half on the attention's arena (model/PLAN.md section 2): the sender core's staging,
# the reduce cores' two landings, the hub core's x and output buffer. Five different cores.
ARENA = {"staging": 0, "landing1": 0, "landing2": PAYLOAD}
ARENA_HUB_X, ARENA_HUB_OUT = 0, PAYLOAD
ARENA_BYTES = 3 * PAYLOAD


class Range:
    """A buffer that is a range of the arena on one core (what the MoE piece asks of a hub buffer is its address)."""

    def __init__(self, address: int, nbytes: int):
        self.address, self.nbytes = int(address), int(nbytes)

    def buffer_address(self) -> int:
        return self.address


def is_mock() -> bool:
    return tp.is_mock()


def replicated(mesh_device, data, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
    return ttnn.from_torch(data, dtype=dtype, layout=layout, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device))


def load_streams(
    mesh_device, layer, split="tp32", root=prepare.DEFAULT_OUT, dense=False, shared_group=prepare.GROUP_SHARED
):
    """The layer's two weight streams as mesh tensors with one shard per chip (fused/moe/prepare.py's files).
    The files' stamp is compared first with what this half is about to run (prepare.check_stamp: the split, the
    entries, the shared expert's group, the format): files of another container are refused, not read."""
    prepare.check_stamp(root, layer, split, dense=dense, shared_group=shared_group)
    chips = mesh_device.get_num_devices()
    out = []
    for which in (0, 1):
        shards = [ttnn.load_tensor(str(prepare.stream_paths(root, layer, split, chip)[which])) for chip in range(chips)]
        rows = shards[0].shape[-2]
        host = ttnn.from_host_shards(shards, mesh_device.shape)
        out.append(ttnn.to_device(host, mesh_device, memory_config=L.stream_memory_config(rows)))
    return out


class MlpLayer:
    """The program and its persistent state. ``chips``: the chips that take part (default all 32; fewer only for
    bring-up: the sum is then over those chips' shares). ``root_gate_up``: gate|up cores per bank on the root."""

    def __init__(
        self,
        mesh_device,
        root=(0, 0),
        chips=None,
        root_gate_up=4,
        dense=False,
        timing=False,
        wait_limit=30_000_000,
        moe_defines=(),
        moe_kwargs=None,
        layer_args=False,
        site=None,
        site_tensors=None,
        transport=None,
        hub_tensors=None,
        split="tp32",
        shared_group=prepare.GROUP_SHARED,
        arena=None,
        root_prefetch_delay_us=None,
        rows=L.ROWS,
        reduce_cores=None,
        site2=None,
        site2_tensors=None,
        f=None,
        shared_with=None,
        pair_sum=None,
        out_split=None,
        root_free=None,
        site_resident=None,
    ):
        """For a caller that chains layers (fused/model); every default is the half as it was:
        site_resident (8 rows; default HY4_MLP_SITE_RESIDENT, else off): the root's site runs in fused/ihc_site's
            resident form on data an EARLIER program's fetch left in the site cores' program-buffer space
            (site_fetch.py): its three data buffers are program buffers behind every other buffer of the root's
            site cores (``site_offset`` after the program was built). The site table must hold the norms' weights
            (set_layer(gamma=None)). The site reader then has no tail: when the shared site has a chain
            (fused/layer_attn site_chain), the root's reduce cores fetch the next attention site into the chain's
            arena range instead (their first processor is idle in this program).
        root_free (8 rows): cores of the root that the MoE piece's placement must leave to other kernels of the
            program (their working cores move to idle cores of their role, as at 16 rows): the cores of ``site``
            when the program's site is not the default one. fused/model runs the dense FFN of a 16-row pass as two
            8-row programs, the second on the second site (its rows as Views: ``site_tensors``).
        rows: token rows of a pass, 8 or 16. 16 (MoE layers, a grouped split): ONE program for 16 rows, the experts'
            and the router's weights streamed once (fused/moe RoutedExperts(rows=16): [16, 32] row tiles through
            hifi_mm16, the large buffers per role); the payload of both cross-chip steps is 196,608 B; the root runs
            two sites side by side (the second on SITE2, rows 8..15); the row mask has 16 bits. The leading post-mix
            is not built at 16 rows (fused/ihc_site: program(post=True) asserts).
        reduce_cores: (a head's, the root's) reduce cores in place of REDUCE / ROOT_REDUCE (16 rows: REDUCE16).
        site2 / site2_tensors (16 rows): the second IhcSite and its {"streams", "y", "xn"} (tensors or
            ihc_site.op.View ranges of the caller's arena), as the attention half's 16-row layer has them
            (AttnLayer.site2, site2_views: keys x / y / xn there); made here when None.
        out_split (16 rows; default True): the chips' partials and F are two 8-row payloads (rows 0..7, rows 8..15,
            each as [8, 32] row tiles: fused/moe RoutedExperts(out_split=)), and F lands as each site's own rows:
            rows 0..7 in the first site's F tensor (site_tensors["f"], the 8-row program's), rows 8..15 in the
            second site's (site2_tensors["f"]; made here when missing). The leading post-mix is then each site's
            ordinary one on its own F: program(post=True) works at 16 rows. False: F as 192 [16, 32] tiles, a
            core's 1/16 (12,288 B) on each core of the FIRST site (the attention half's 16-row F layout; ``f``),
            and no post-mix (fused/ihc_site does not take such an F apart).
        f (16 rows, out_split False): F's buffer; made here when None.
        pair_sum: the reduce cores' sums two slots at a time through the FPU (Transport(pair_sum=); default:
            HY4_MLP_PAIR_SUM, else on); set on a caller's transport as well.
        shared_with: another MlpLayer, built first with the larger row count and its own arena: the other program
            set of the same layers ("the 8-row programs on the 16-row layout"). This one then uses that one's arena
            at its offsets, its site and the site's rows, its hub's small tensors (scores, picks, bias, status, the
            mask word: ONE word, written by set_rows of the set that runs next) and, where the placement is the same
            (every chip but a root that runs two sites), its MoE instance's hand-over words and row buffers. Its own:
            F's rows on the site (the two sets' F differ in layout), the transport's words, the root's words.
        layer_args: ONE MlpLayer serves many layers: the expert and router streams' addresses and the router's bias
            travel as runtime arguments of each launch (RoutedExperts(stream_rt, bias_rt)), so descriptors built
            after different set_layer calls are the same program; nothing per layer is left in L1 but the norm's
            gamma, which set_layer(gamma=None) takes from the site table (IhcSite.site_table(gammas=...)).
        site / site_tensors: an IhcSite and its {"streams", "f", "y", "xn"} tensors that another half already has
            (the root's site state is one for the whole layer), instead of making them.
        transport: a function (mesh_device, topology, hub, x) -> Transport, in place of a transport of this half's
            own (for one on another half's arena).
        hub_tensors: RoutedExperts(hub_tensors=...) for the chips' instance (the root's takes the same ones).
        split: the expert layout, a split of fused/moe/prepare.py: "tp32" (1/32 of every expert on every chip) or
            "tp8g4" (a mesh column is a group that owns 64 experts, 1/8 of each on each of its 8 chips; the shared
            expert on group ``shared_group``; PLAN.md section 15). The dense FFN has the tp32 form only.
        arena: this half's transport buffers and the hub's x / output buffer as ranges of one L1 tensor of its own
            (ARENA; 294,912 B of address space instead of 589,888 B), the form fused/model runs this half in on
            the attention's arena. Default: on for a grouped split without a caller's transport (its activation
            buffer is 202,752 B larger on every core, which the root's site cores do not have beside 702,720 B of
            tensors: PLAN.md 15.5), off otherwise (the half as it was)."""
        self.mesh = mesh_device
        self.topo = tp.Topology(tuple(mesh_device.shape), root, chips)
        self.timing = timing
        # (site_resident: the environment's default for the 8-row program on its own layout only; asked for by
        # argument, anything else is refused)
        plain = rows == L.ROWS and not root_free and shared_with is None
        self.site_resident = (SITE_RESIDENT_DEFAULT and plain) if site_resident is None else bool(site_resident)
        assert not self.site_resident or plain, "site_resident: the 8-row program on the first site of its own layout"
        assert rows in (L.ROWS, ROWS16), rows
        self.rows = rows
        self.payload = 2 * rows * HIDDEN
        wide = rows == ROWS16
        assert not wide or (not dense and split != "tp32"), "16 rows: a MoE layer in a grouped split"
        heads, roots = reduce_cores if reduce_cores is not None else ((REDUCE16, ROOT_REDUCE) if wide else (REDUCE, ROOT_REDUCE))
        self.reduce, self.root_reduce = [tuple(c) for c in heads], [tuple(c) for c in roots]
        self.pair_sum = pair_sum if pair_sum is not None else (PAIR_SUM if PAIR_SUM is not None else True)
        # dense: layer 0's FFN as DENSE_SLICES always-on plain slots of two BFP4 terms each (fused/moe/prepare.py
        # dense_experts), no router: the slots are the same on every step and are written to the hubs' meta buffers
        self.dense = dense
        self.split = split
        self.groups = prepare.split_groups(split)  # None, or (chips per group, groups)
        self.shared_group = shared_group
        if self.groups:
            assert not dense, "the dense FFN is stored as tp32 (PLAN.md 15.3)"
            assert (
                tuple(mesh_device.shape) == self.groups
            ), f"split {split} is for a mesh of {self.groups} (rows, columns)"
            assert 0 <= shared_group < self.groups[1]
        share = prepare.split_share(split)
        if arena is None:
            arena = self.groups is not None and transport is None
        self.arena = None
        self._arena_map = None
        if arena:
            assert transport is None and hub_tensors is None, "arena: this half's own transport and hub buffers"
            a_bytes, a_map = (ARENA16_BYTES, ARENA16) if wide else (ARENA_BYTES, ARENA)
            a_x, a_out = (ARENA16_HUB_X, ARENA16_HUB_OUT) if wide else (ARENA_HUB_X, ARENA_HUB_OUT)
            small = {}
            if shared_with is not None and shared_with.arena is not None:
                # the other set's arena at ITS offsets (its staging, landings and hub ranges hold this set's smaller
                # or larger payload from the same starts), its site and the site's rows, its hub's small tensors: the
                # two program sets of the same layers on one layout
                host = shared_with
                assert self.payload <= host.payload, "shared_with: the set with the larger rows is built first"
                a_bytes, a_map, (a_x, a_out) = host._arena_bytes, host._arena_map, host._arena_hub
                self.arena = host.arena
                assert site is None and site_tensors is None
                site, site_tensors = host.site, dict(streams=host.streams, y=host.y, xn=host.xn)
                small = {name: getattr(host.op, name) for name in host._hub_names if name not in ("x", "out")}
            else:
                self.arena = tp.core_buffer(mesh_device, tp.grid_set(mesh_device), a_bytes, ttnn.uint32, width=256)
            self._arena_bytes, self._arena_hub, self._arena_map = a_bytes, (a_x, a_out), a_map
            base = tp.address(self.arena)
            hub_tensors = {"x": Range(base + a_x, self.payload), "out": Range(base + a_out, self.payload), **small}
            transport = lambda mesh, topo, hub, x: tp.Transport(
                mesh,
                topo,
                hub,
                SENDER,
                self.reduce,
                self.payload,
                root_reduce_cores=self.root_reduce,
                wait_limit=wait_limit,
                timing=timing,
                arena=(self.arena, a_map),
                x_address=x.buffer_address(),
                pair_sum=self.pair_sum,
            )
        defines = list(moe_defines) + ([("HY4_TIMING", "1")] if timing else [])
        # the MoE piece's measured best: rectangular placement, 4 down cores per bank, the router cores cutting
        # their 32 experts to each row's 8 best so that the hub merges 8 short lists (25 us of software against 82)
        kwargs = dict(
            router=True,
            num_experts=E,
            n_plain=1,
            plain_id0=E,
            plain_terms=2,
            mode="rect",
            down_per_bank=4,
            router_candidates=True,
        )
        if dense:
            kwargs = dict(router=False, plain_terms=2, mode="rect", down_per_bank=4)
        if self.groups:
            # a chip's stream entries: its group's E / groups experts (local ids), then the shared expert's two
            # terms; the group's first expert and whether the chip has the plain slot are set chip by chip
            # (_group_args). The buffers are sized for the worst chip: 64 picks in one group and the plain slot.
            count = E // self.groups[1]
            kwargs.update(expert_count=count, plain_id0=count)
        if not dense:  # the time options (moe_defaults); the caller's moe_kwargs win, switch by switch
            kwargs.update(moe_defaults(arena=bool(arena) or transport is not None))
        kwargs.update(moe_kwargs or {})
        if not kwargs.get("router_rows"):
            kwargs.pop("router_cut2", None)  # (a form of router_rows)
        if not kwargs.get("router_cut2"):
            kwargs.pop("router_scan", None)  # (a form of router_cut2)
        if not kwargs.get("router_prefetch"):
            kwargs.pop("router_prefetch_delay", None)
        self.layer_args = layer_args
        if layer_args:
            kwargs.update(stream_rt=True, bias_rt=not dense)
        self.out_split = wide and (True if out_split is None else bool(out_split))
        if wide:
            kwargs.update(rows=rows, out_split=self.out_split)
        if (wide or kwargs.get("role_buffers")) and reduce_cores is None:
            # (the large buffers per role: a head's reduce cores outside the down columns)
            self.reduce = [tuple(c) for c in REDUCE16]
        other = shared_with
        chip_kwargs = dict(kwargs, tensors_from=other.op) if other is not None else kwargs
        self.op = moe.RoutedExperts(mesh_device, share, defines=defines, hub_tensors=hub_tensors, **chip_kwargs)
        self._hub_names = ("x", "out", "meta", "status") + (
            ("scores", "bias", "picks", "cand") if self.op.router else ()
        )
        # moe_kwargs row_mask=True: the rows that decode in a pass (set_rows; the MoE hub's word, on every chip)
        self.row_mask = bool(getattr(self.op, "row_mask", False))
        if self.row_mask:
            self._hub_names += ("rows",)
        # (the root's instance takes the first one's hub tensors: given to it at once, nothing to free)
        root_tensors = {name: getattr(self.op, name) for name in self._hub_names}
        root_kwargs = dict(kwargs, gate_up_per_bank=root_gate_up)
        if kwargs.get("router_prefetch") and "router_prefetch_delay" not in kwargs:
            # the root's router cores start their prefetch when the site has fetched its fn pages (the site reads
            # them from DRAM at the launch: together the site took 43.1 us instead of 33.3, log g50m_lat_full)
            default = ROOT_PREFETCH_DELAY16 if wide else ROOT_PREFETCH_DELAY
            if self.site_resident and "HY4_MLP_ROOT_DELAY_US" not in os.environ:
                # (the resident site reads nothing from DRAM at the launch, and x reaches the root's hub 15 us
                # earlier: held back, the root's router phase was 35.1 us against 29.0, log g50x_sr_lat_solo)
                default = 0
            delay = default if root_prefetch_delay_us is None else int(root_prefetch_delay_us * 1350)
            root_kwargs["router_prefetch_delay"] = delay
            if kwargs.get("pre_slots") or kwargs.get("plain_early"):
                # (the root's early expert reads keep off the launch as its router prefetch does, for the same reason)
                root_kwargs["early_delay"] = delay
        if kwargs.get("pre_slots") or kwargs.get("plain_early"):
            # The root's early reads cross its X1' send (the 6-layer model, log g50m3_map6_pre6: "site done -> x at
            # the root's hub" 10.3 -> 13.8 us on average with 6 early slots read from the launch). Two knobs:
            # HY4_MLP2_ROOT_EARLY_US=<us>: the root's early expert reads wait that long after the launch;
            # HY4_MLP2_ROOT_PRE=<n>: the root's number of early slots (0: none; the other chips keep theirs).
            if "HY4_MLP2_ROOT_EARLY_US" in os.environ:
                root_kwargs["early_delay"] = int(float(os.environ["HY4_MLP2_ROOT_EARLY_US"]) * 1350)
            if "HY4_MLP2_ROOT_PRE" in os.environ and kwargs.get("pre_slots"):
                root_kwargs["pre_slots"] = int(os.environ["HY4_MLP2_ROOT_PRE"])
        # 16 rows: the second site's cores leave the root's MoE placement (their working cores to idle ones)
        self.site2_cores = []
        if wide:
            (ox, oy), per = SITE2["origin"], SITE2["per_row"]
            self.site2_cores = [(ox + i % per, oy + i // per) for i in range(SITE2["num_cores"])]
            root_kwargs["relocate"] = self._root_moves(root_gate_up, kwargs.get("down_per_bank", 4))
        elif root_free:
            self.site2_cores = [tuple(c) for c in root_free]
            root_kwargs["relocate"] = self._root_moves(root_gate_up, kwargs.get("down_per_bank", 4))
        if other is not None and other.rows == rows and not root_free:  # (another placement: its own words)
            root_kwargs["tensors_from"] = other.op_root
        self.op_root = moe.RoutedExperts(mesh_device, share, defines=defines, hub_tensors=root_tensors, **root_kwargs)
        self._adopt_root()
        hub = (self.op.hub.x, self.op.hub.y)
        if transport is not None:
            self.t = transport(mesh_device, self.topo, hub, self.op.x)
        else:
            self.t = tp.Transport(
                mesh_device,
                self.topo,
                hub,
                SENDER,
                self.reduce,
                self.payload,
                x=self.op.x,
                root_reduce_cores=self.root_reduce,
                wait_limit=wait_limit,
                timing=timing,
                pair_sum=self.pair_sum,
            )
        # (a caller's transport is this half's too: its reduce cores are read back, and its reduce cores' kind of
        # sum is this half's choice: the model's MLP transport follows HY4_MLP_PAIR_SUM without an edit there)
        self.t.pair_sum = self.pair_sum
        self.reduce = [tuple(c) for c in self.t.reduce_cores((-1, -1))]
        self.root_reduce = [tuple(c) for c in self.t.reduce_cores(self.topo.root)]
        # link2: X6 over the two fabric links (SENDER2 above); 8 token rows, a transport whose staging is an arena
        # (read when the layer is built: a test builds several forms in one process)
        # (a level: 1 the reduce; 2 also the broadcast)
        link2 = int(os.environ.get("HY4_MLP_LINK2", "0"))
        self.link2 = link2 if rows == L.ROWS and getattr(self.t, "_arena", False) else 0
        if self.link2:
            assert SENDER2 not in self.reduce and SENDER2 != tuple(hub), "link2: (6, 8) has another role on a chip"
            if self.t.sender2 is None:
                self.t.set_plane2(SENDER2)
            assert self.t.sender2 == SENDER2
        if self.link2 >= 2:
            working = {(c.x, c.y) for c in list(self.op_root.all_g) + list(self.op_root.all_d)}
            other = working | set(self.root_reduce) | {(c.x, c.y) for c in self.op_root.fin} | {SENDER, tuple(hub)}
            other |= {(c.x, c.y) for c in self.op_root.r_cores}
            assert X_SENDER2 in self.reduce and X_SENDER2 not in other, "link2: (0, 5) is not an idle core of the root"
            if self.t.x_sender2 is None:
                self.t.set_x_plane2(X_SENDER2)
            assert self.t.x_sender2 == X_SENDER2
        assert self.t.payload_bytes == self.payload, (self.t.payload_bytes, self.payload)
        self.cfg = IHCConfig(dim=HIDDEN)
        self.site = site if site is not None else IhcSite(mesh_device, self.cfg, f_dtype=ttnn.bfloat16, **SITE)
        given = site_tensors or {}
        self.xn = given["xn"] if "xn" in given else self.site.empty_rows(ttnn.bfloat16)
        self.y = given["y"] if "y" in given else self.site.empty_rows(ttnn.float32)
        self.f = given["f"] if "f" in given else self.site.empty_rows(ttnn.bfloat16)
        self.streams = (
            given["streams"] if "streams" in given else self.site.streams_to_device(torch.zeros(L.ROWS, 4, HIDDEN))
        )
        self.site2 = self.site2_tensors = None
        if wide:
            # the second site (rows 8..15) and its rows; F [16, 6144] as [16, 32] tiles, a core's 1/16 on each core
            # of the first site, in the reduce's order (2 site cores a reduce core, as at 8 rows)
            self.site2 = site2 if site2 is not None else IhcSite(mesh_device, self.cfg, f_dtype=ttnn.bfloat16, **SITE2)
            assert [(c.x, c.y) for c in self.site2.cores] == self.site2_cores, "the second site: SITE2's cores"
            s2 = dict(site2_tensors or {})
            for name, make in (
                ("streams", lambda: self.site2.streams_to_device(torch.zeros(L.ROWS, 4, HIDDEN))),
                ("y", lambda: self.site2.empty_rows(ttnn.float32)),
                ("xn", lambda: self.site2.empty_rows(ttnn.bfloat16)),
            ):
                if name not in s2:
                    s2[name] = make()
            if self.out_split and "f" not in s2:
                s2["f"] = self.site2.empty_rows(ttnn.bfloat16)
            self.site2_tensors = s2
            if not self.out_split:
                cores = [(c.x, c.y) for c in self.site.cores]
                self.f = f if f is not None else tp.core_buffer(mesh_device, cores, self.payload // len(cores))
        self._check_cores()
        # hub_early (HY4_MLP_HUB_EARLY=1 / 0): the MoE hub's bias copy (layer_args: 256 runtime arguments) and its
        # clearing of 336 status words before the hub waits for x instead of between x's arrival and its multicast
        # (kernels/mlp_hub.cpp, fused/moe hub_router.cpp hy4_moe_hub_early). MoE layers only.
        self.hub_early = HUB_EARLY_DEFAULT
        # x_stream (HY4_MLP2_XSTREAM=1; off by default; MoE layers, 8 rows, this half's own transport): every hub
        # forwards x to its chip's cores packet by packet while X1' lands, instead of 98 KB behind its count; the
        # root's hub has its own slot when the root's senders start (kernels/mlp_hub.cpp HY4L_X_STREAM).
        self.x_stream = (
            os.environ.get("HY4_MLP2_XSTREAM", "0") == "1" and not self.dense and rows == L.ROWS and hasattr(self.t, "chunk")
        )
        if os.environ.get("HY4_MLP2_XSTREAM", "0") == "1" and not self.dense:
            print(f"HY4_MLP2 x_stream {'on' if self.x_stream else 'NOT on'}: rows {rows}, transport {type(self.t).__name__}, packets of {getattr(self.t, 'chunk', None)} B, x parts {2 if self.link2 >= 2 else 1}")
        self.site_offset = None  # where the resident site's data lie in the site cores' buffer space (a built program)
        # HY4_SITE_SPLIT_MLP=1 (with the resident site and the attention's split site; the caller of the layer
        # programs, fused/model Stack.layer_programs, sets these per layer; off: None / False, nothing changes):
        # site_split_now: THIS program's site runs in fused/ihc_site's split form on the terms the P1 before left
        #     in its resident place (that P1's tail: AttnLayer.mlp_tail_offset);
        # site_after: the site-table entry of the NEXT layer's MLP site, whose data the root's reduce cores bring
        #     to that same place behind the next attention site's (site_fetch.py append_relay(after=)): the next
        #     layer's P1 turns them into terms there, so its P2 fetches nothing;
        # site_place_pad: bytes between the site cores' other buffers and the resident place, so that the place
        #     is the same in the unsplit and in the split program (the split site's exchange buffer is two pages
        #     longer): the relay of an unsplit program writes where the split program behind it reads.
        self.site_split_now = False
        self.site_after = None
        self.site_place_pad = False
        self.chain_hold_us = CHAIN_HOLD_US
        self.fetch_stamps = None  # (measurement) an L1 address of 4 words on the root's reduce cores for the relay
        self.gamma = None
        self.table = None
        self.w_gate_up = self.w_down = None
        self._programs = {}
        # (a caller's own buffer: the caller writes it; shared_with: the mask word is the other set's too, and stays)
        if self.row_mask and isinstance(self.op.rows, ttnn.Tensor) and shared_with is None:
            self.set_rows((1 << self.rows) - 1)
        ttnn.synchronize_device(mesh_device)

    # ------------------------------------------------------------------------------------------ construction
    def _adopt_root(self):
        """The root's MoE instance: its hub on the common hub core, its finishers and router cores out of the
        site's way, and the first instance's hub tensors in place of its own."""
        op, root = self.op, self.op_root
        for name in self._hub_names:
            assert getattr(root, name) is getattr(op, name)
        cc = lambda cores: [ttnn.CoreCoord(*c) for c in cores]
        root.hub = op.hub
        root.fin = cc(ROOT_FINISHERS)[: root.NF]
        root.r_cores = cc(ROOT_ROUTER)[: len(root.r_cores)]

    def _root_moves(self, gate_up_per_bank, down_per_bank):
        """16 rows, RoutedExperts(relocate=) of the root's instance: every core of the rectangular placement that is
        a core of the second site leaves it; a working one goes to the idle core of its role (outside the site) whose
        grid row is nearest (a DRAM read travels east along its bank's row, then south)."""
        pl = moe.place_rect(self.mesh, gate_up_per_bank // 2, down_per_bank // 2)
        site = set(self.site2_cores)
        xy = lambda c: (c.x, c.y)
        moves, taken = {}, set()
        for kind, idle in ((0, pl.idle_gate_up), (1, pl.idle_down)):
            spare = [xy(c) for c in idle if xy(c) not in site]
            for c in idle:
                if xy(c) in site:
                    moves[xy(c)] = None
            for b in sorted(pl.readers):
                cores = pl.readers[b][:gate_up_per_bank] if kind == 0 else pl.readers[b][gate_up_per_bank:]
                for c in cores:
                    if xy(c) in site:
                        left = [t for t in spare if t not in taken]
                        assert left, f"the root has no idle core left for {xy(c)}"
                        to = min(left, key=lambda t: (abs(t[1] - c.y), t[0]))
                        taken.add(to)
                        moves[xy(c)] = to
        return moves

    def _check_cores(self):
        xy = lambda cores: {(c.x, c.y) for c in cores}
        hub = {(self.op.hub.x, self.op.hub.y)}
        self._role_cores = {
            id(op): (list(op.g_kernel_cores), list(op.d_kernel_cores)) for op in (self.op, self.op_root)
        }
        # (fused/moe role_buffers) a chip's reduce cores and its sender are in none of its down rectangles
        for op, reduce in ((self.op, self.reduce), (self.op_root, self.root_reduce)):
            if getattr(op, "role_buffers", False):
                assert not (xy(op.act_cores) & (set(reduce) | {SENDER})), "a reduce core in a down column"
        for name, op, coord, extra in (
            ("chip", self.op, None, {SENDER}),
            ("head", self.op, "head", set(self.reduce) | {SENDER}),
            ("root", self.op_root, "root", set(self.root_reduce) | {SENDER} | xy(self.site.cores) | set(self.site2_cores)),
        ):
            g, d = self._kernel_cores(op, head=coord is not None)
            # a head's reduce cores may take idle cores of the MoE roles (they run nothing there), never working ones
            assert not ((xy(op.all_g) | xy(op.all_d)) & extra), f"{name}: a reduce core is a working MoE core"
            used = xy(g) | xy(d) | xy(op.fin) | xy(op.r_cores)
            assert not (used & hub) and not (used & extra) and not (hub & extra), f"{name}: core roles overlap"
            assert len(xy(op.fin)) == op.NF and len(xy(op.r_cores)) == (op.router_cols if op.router else 0)

    def _kernel_cores(self, op, head):
        """The cores that run the MoE piece's gate|up and down kernels on a chip: the piece's (working cores and the
        idle ones that complete the rectangles), on a head without the idle ones its reduce cores take."""
        g, d = self._role_cores[id(op)]
        if not head:
            return g, d
        taken = set(self.root_reduce if op is self.op_root else self.reduce)
        if op is self.op_root and getattr(self, "link2", 0) >= 2:  # (the root's second sender core)
            taken.add(X_SENDER2)
        keep = lambda cores: [c for c in cores if (c.x, c.y) not in taken]
        return keep(g), keep(d)

    def group(self, coord):
        """Grouped split: (group, slice) of the chip at ``coord``: its mesh column and its mesh row."""
        return int(coord[1]), int(coord[0])

    def _group_args(self, op, coord):
        """Grouped split: the hub's compile-time arguments that differ between chips (hub_router.cpp arguments 12
        and 14): the chip's group's first expert, and the plain slot on the shared expert's group only."""
        if self.groups:
            group, _ = self.group(coord)
            op.expert_base = group * op.expert_count
            op.n_plain = 1 if group == self.shared_group else 0
            guesses = getattr(self, "pre", None)
            op.pre_ids = None if guesses is None else guesses[group]  # (RoutedExperts(pre_slots=): the layer's guesses)

    def n_down(self, coord):
        return len((self.op_root if tuple(coord) == self.topo.root else self.op).all_d)

    # ------------------------------------------------------------------------------------------ weights
    def set_layer(
        self, layer, sites, site_index, gamma, router_weight=None, router_bias=None, streams=None, table=None
    ):
        """The layer's data: ``sites`` [(fn, base, scale), ...] the iHC sites in the DRAM table (``site_index``: the
        MLP site of this layer), ``gamma`` the pre-norm's weight [6144], the router's weight [256, 6144] and bias
        [256], and the expert weight streams (default: the prepared files of ``layer``).
        table: a site table that exists (IhcSite.site_table) in place of ``sites``; gamma None: that table holds the
        norms' weights too. With layer_args the object can be given one layer after another: ``layer_state()``
        returns what a later ``use(state)`` puts back before that layer's descriptors are built."""
        self.site_index = site_index
        self.pre = pre_guesses(layer, self.groups[1]) if (self.groups and not self.dense) else None
        if self.rows != L.ROWS and table is None and gamma is not None:
            # 16 rows: both sites take the norm's weight from the DRAM table (no L1 tensor per norm on either's cores)
            table, gamma = self.site.site_table(sites, gammas=[gamma] * len(sites)), None
        assert self.rows == L.ROWS or gamma is None, "16 rows: the norm's weight comes from the site table"
        self.table = table if table is not None else self.site.site_table(sites)
        self.gamma = self.site.gamma_to_device(gamma) if gamma is not None else None
        op = self.op
        if self.dense:
            ids = [2 * j for j in range(DENSE_SLICES)]  # slice j: stream entries 2 j and 2 j + 1 (its two terms)
            meta = L.meta_words(ids, torch.ones(L.ROWS, DENSE_SLICES), n_plain=DENSE_SLICES)
            ttnn.copy_host_to_device_tensor(replicated(self.mesh, meta, ttnn.uint16), op.meta)
        else:
            self._set_router(router_weight, router_bias)
        self.w_gate_up, self.w_down = (
            streams
            if streams is not None
            else load_streams(self.mesh, layer, split=self.split, dense=self.dense, shared_group=self.shared_group)
        )
        router_address = 0 if self.dense else op.w_router.buffer_address()
        for one in (self.op, self.op_root):  # the cores' constants: hand-over words zero, roles, stream addresses
            words = one._core_words(self.w_gate_up, self.w_down).to(torch.int32)
            ttnn.copy_host_to_device_tensor(replicated(self.mesh, words, ttnn.uint32), one.sync)
            one._core_words_key = (
                ("stream_rt",)
                if one.stream_rt
                else (self.w_gate_up.buffer_address(), self.w_down.buffer_address(), router_address)
            )
        self._programs = {}
        ttnn.synchronize_device(self.mesh)

    def _set_router(self, router_weight, router_bias):
        op = self.op
        op.w_router = ttnn.from_torch(
            router_weight.float().T.contiguous()[None, None],
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=L.stream_memory_config(L.K_TILES * L.TILE),
        )
        q = torch.round(router_bias.double() * (1 << 30)).to(torch.int32).reshape(1, E)
        ttnn.copy_host_to_device_tensor(replicated(self.mesh, q, ttnn.int32), op.bias)
        self.op_root.w_router = op.w_router
        op.bias_values = self.op_root.bias_values = q.flatten().tolist()

    # ------------------------------------------------------------------------------------------ programs
    def _norm_out(self, block=None):
        """block (16 rows): the site of token rows 8 block .. 8 block + 7: both write their rows into the staging's
        [16, 32] tiles and count their shards on site core 0 of block 0, which makes the broadcast's op ready."""
        root = self.site.cores[0]
        sender, staging, ready, bit = self.t.x_source_args()
        blocks = {}
        if block is not None:
            blocks = dict(block=block, blocks=self.rows // L.ROWS, gather_core=self.t.noc_word((root.x, root.y)))
        if self.link2 >= 2:  # the second half of x through the root's second sender core
            assert block is None
            sender2, staging2, ready2, bit2 = self.t.x_source2_args()
            half = len(self.site.cores) // 2
            assert half * (self.payload // len(self.site.cores)) == self.t.x_half
            blocks = dict(sender2=sender2, staging2=staging2, ready2=ready2, ready_bit2=bit2, split=half)
        return NormOut(
            **blocks,
            gamma=self.gamma,
            xn=self.xn if not block else self.site2_tensors["xn"],
            sender=sender,
            staging=staging,
            ready=ready,
            ready_bit=bit,
            gather=self.t.word_address(tp.W_GATHER),
            status=self.t.word_address(tp.W_STATUS),
            wait_limit=self.t.wait_limit,
            stamps=self.t.word_address(tp.W_STAMP) if self.timing else 0,
        )

    def _chip_program(self, coord, post):
        topo, t = self.topo, self.t
        root = coord == topo.root
        op = self.op_root if root else self.op
        self._group_args(op, coord)
        op.g_kernel_cores, op.d_kernel_cores = self._kernel_cores(op, head=topo.is_head(coord))
        desc, io = op.descriptor(self.w_gate_up, self.w_down)
        hub = desc.kernels[0]
        assert str(hub.kernel_source).endswith("hub.cpp" if self.dense else "hub_router.cpp"), hub.kernel_source
        hub.kernel_source = str(KERNEL_DIR / "mlp_hub.cpp")
        hub.defines = list(hub.defines) + t.defines + ([("HY4_MLP_GIVEN", "1")] if self.dense else [])
        if self.hub_early and not self.dense:
            hub.defines = list(hub.defines) + [("HY4_HUB_EARLY", "1")]
        if self.x_stream:
            # (kernels/mlp_hub.cpp HY4L_X_STREAM: the bytes of a packet of the broadcast)
            hub.defines = list(hub.defines) + [("HY4L_X_STREAM", str(t.chunk))]
        hub.compiler_include_paths = [str(moe.KERNEL_DIR), str(tp.KERNEL_DIR)]
        if self.dense:
            rt = [op.x.buffer_address(), op.meta.buffer_address(), op.status.buffer_address()]
        else:
            rt = [
                op.x.buffer_address(),
                op.status.buffer_address(),
                op.scores.buffer_address(),
                op.bias.buffer_address(),
            ]
            rt += [op.picks.buffer_address(), op.cand.buffer_address()]
            if op.bias_rt:  # the bias follows the six addresses; this half's own arguments move behind it
                assert len(rt) == op.BIAS_ARG
                rt += op.bias_args()
                hub.defines = list(hub.defines) + [("HY4_MLP_BASE", str(len(rt)))]
        planes = 2 if self.link2 and not root else 1
        x_planes = 2 if self.link2 >= 2 else 1
        hub.defines = list(hub.defines) + t.feed_defines(planes) + t.x_defines(x_planes)
        rt += [self.n_down(coord), op.out.buffer_address()] + t.feed_args(coord, planes)
        hub.runtime_args[op.hub.x][op.hub.y] = rt
        if topo.is_head(coord):
            # (F as a View: a range of another tensor on the site's cores)
            f = self.f
            targets, f_address = None, tp.address(f.tensor) + f.offset if hasattr(f, "offset") else f.buffer_address()
            if root and self.out_split:
                # F is two 8-row payloads: the first half of the reduce cores hold rows 0..7 (the first site's F
                # rows, in its core order), the second half rows 8..15 (the second site's)
                half = t.parts // 2
                assert t.parts % 2 == 0
                targets, f_address = [], []
                for site, f in ((self.site, self.f), (self.site2, self.site2_tensors["f"])):
                    cores = [(c.x, c.y) for c in site.cores]
                    per = len(cores) // half
                    assert per * half == len(cores)
                    targets += [cores[k * per : (k + 1) * per] for k in range(half)]
                    address = tp.address(f.tensor) + f.offset if hasattr(f, "offset") else f.buffer_address()
                    f_address += [address] * half
            elif root:
                site = [(c.x, c.y) for c in self.site.cores]
                per = len(site) // t.parts
                targets = [site[k * per : (k + 1) * per] for k in range(t.parts)]
            t.add_reduce(desc, coord, targets, f_address, planes=planes)
        if root and self.rows != L.ROWS:
            # 16 rows: two sites side by side, one per row block (as the attention half's P1 at 16 rows). The
            # post-mix of a 16-row F (its [16, 32] tiles taken apart per block) is not built in fused/ihc_site.
            assert not post or self.out_split, "16 rows, F as [16, 32] tiles: the leading post-mix is not built"
            s2 = self.site2_tensors
            for site, streams, y, f, block in (
                (self.site, self.streams, self.y, self.f, 0),
                (self.site2, s2["streams"], s2["y"], s2.get("f"), 1),
            ):
                s_io, s_desc = site.program(
                    streams,
                    f=f if post else None,
                    params=SiteRef(self.table, self.site_index),
                    y=y,
                    norm_out=self._norm_out(block),
                )
                desc.kernels = list(desc.kernels) + list(s_desc.kernels)
                desc.cbs = list(desc.cbs) + list(s_desc.cbs)
                desc.semaphores = list(desc.semaphores) + list(s_desc.semaphores)
                io = io + s_io
        elif root:
            s_io, s_desc, resident_cbs = self._site_program(post)
            desc.kernels = list(desc.kernels) + list(s_desc.kernels)
            desc.cbs = list(desc.cbs) + list(s_desc.cbs)
            desc.semaphores = list(desc.semaphores) + list(s_desc.semaphores)
            io = io + s_io
        t.add_sender(desc, coord, planes, x_planes)
        if root and self.site_resident:
            io = io + self._place_resident(desc, resident_cbs)
        return desc, io

    def _site_program(self, post):
        """(io, descriptor, resident buffers) of the root's site. site_resident: the site in fused/ihc_site's resident
        form, its three data buffers (constants page, norm weight, fn^T: the order of a site's run) taken out of
        the descriptor and returned as program buffers for _place_resident."""
        site = self.site
        kwargs = dict(
            f=self.f if post else None,
            params=SiteRef(self.table, self.site_index),
            y=self.y,
            norm_out=self._norm_out(),
        )
        # (the split attention site, fused/ihc_site IhcSite.split: this site's compute kernel goes on to leave the next
        # attention site's terms in the chain's range; the pages come from this site's own tail, or with the resident
        # form from the relay on the root's reduce cores, which counts them in on every site core)
        nxt = site.chain_next(self.site_index) if site.chain is not None else None
        terms = getattr(site, "split", False) and nxt is not None and 0 <= nxt < self.table.sites
        split = bool(self.site_split_now) and post
        self._site_split_built = split  # (for _place_resident: which form the program just built has)
        assert not split or (self.site_resident and site.split), "site_split_now: the resident site, the split form"
        # (the site cores count their hand-over of x on the relay cores wherever a relay may write the place behind
        # it: every split program, and an unsplit one whose relay has the after-jobs)
        dead = self.site_resident and (split or self.site_after is not None)
        self._site_dead_built = dead
        kwargs["pad"] = getattr(site, "pads", {}).get("mlps" if split else ("mlpd" if dead else "mlp"), 0)
        if split:
            kwargs["split"] = True
        if dead:
            kwargs["dead"] = dict(
                sem=site.sem_base + sf.DEAD_SEM, to=[self.t.noc_word(c) for c in self._fetch().relay_of(self.root_reduce)]
            )
        if not self.site_resident:
            return (*site.program(self.streams, terms="own" if terms else None, **kwargs), [])
        assert self.gamma is None and self.table.gamma is not None, "site_resident: the norm's weight in the site table"
        had = (site.chain, site.chain_next)
        if site.chain is None:
            # (the resident form names its data as ranges of an L1 tensor: any that holds a site's bytes on the site
            # cores will do for the descriptor, the three buffers are replaced below)
            assert self.arena is not None, "site_resident without a chain on the site: MlpLayer(arena=True)"
            root_arena = ttnn.get_device_tensors(self.arena)[self.topo.chip(self.topo.root)]
            site.set_chain(root_arena, 0, 0, lambda index: None, io=self.arena)
        try:
            s_io, s_desc = site.program(self.streams, resident=True, terms="relay" if terms else None, **kwargs)
        finally:
            site.chain, site.chain_next = had
        b = site.cb_base
        ids = (b + 5, b + 10, b + 2)  # CB_CONST, CB_GAMMA, CB_W of fused/ihc_site op.py
        by_id = {int(cb.format_descriptors[0].buffer_index): cb for cb in s_desc.cbs}
        sizes = (sf.PAGE, site.py * sf.PAGE, 4 * site.px * sf.PAGE)
        assert [by_id[i].total_size for i in ids] == list(sizes), [by_id[i].total_size for i in ids]
        resident = [
            ttnn.CBDescriptor(
                total_size=by_id[i].total_size,
                core_ranges=site.grid,
                format_descriptors=list(by_id[i].format_descriptors),
            )
            for i in ids
        ]
        s_desc.cbs = [cb for cb in s_desc.cbs if int(cb.format_descriptors[0].buffer_index) not in ids]
        return s_io, s_desc, resident

    def _fetch(self):
        if getattr(self, "_site_fetch", None) is None or self._site_fetch.table is not self.table:
            self._site_fetch = sf.SiteFetch(self.mesh, self.site, self.table)
        return self._site_fetch

    def _place_resident(self, desc, resident_cbs):
        """site_resident, the root's program complete but for these: the site's three data buffers LAST on the site
        cores (so that nothing of this program lies behind them and their place is this program's alone to fix:
        ``site_offset``), and the fetch of the next attention site into the site's chain range by the root's reduce
        cores, when the site has a chain. Returns the io tensors to add."""
        site_cores = [(c.x, c.y) for c in self.site.cores]
        ends = sf.cb_ends(desc)
        self.site_offset = max(ends.get(c, 0) for c in site_cores)
        site = self.site
        if self.site_place_pad:
            # (one place for every program of this object: the site's own scratch buffers differ by form: the split
            # site's exchange buffer is (K + 3) // 4 pages, the unsplit site's (K + 7) // 8; a program without a
            # tail has no signal buffer. The place is where the longest form, split with a tail, puts it.)
            b = site.cb_base
            scratch = {b + 6, b + 7, b + 18, b + 13}  # CB_XCHG, CB_XCHG2, CB_PART, the tail's signal (ihc_site op.py)
            have = sum(
                cb.total_size
                for cb in desc.cbs
                if int(cb.format_descriptors[0].buffer_index) in scratch
                and not (cb.has_buffer() if callable(cb.has_buffer) else cb.has_buffer)
                and set(site_cores) & {(c.x, c.y) for c in ttnn.corerange_to_cores(cb.core_ranges)}
            )
            lead = ((site.K + 3) // 4 + (site.K + 15) // 16 + 1) * sf.PAGE + 64 - have
            assert lead >= 0 and lead % 16 == 0, lead
            if lead:
                taken = {int(cb.format_descriptors[0].buffer_index) for cb in resident_cbs}
                pad_id = [i for i in sf.free_cb(desc, site_cores, 4) if i not in taken][0]
                desc.cbs = list(desc.cbs) + [sf.plain_cb(pad_id, site_cores, lead)]
                self.site_offset += lead
            seen = getattr(self, "_site_places", set())
            seen.add(self.site_offset)
            self._site_places = seen
            assert len(seen) == 1, f"the resident site's place differs between this object's programs: {sorted(seen)}"
        desc.cbs = list(desc.cbs) + list(resident_cbs)
        if getattr(self, "_site_dead_built", False):
            self._fetch().dead_semaphore(desc, self.root_reduce, site.sem_base + sf.DEAD_SEM)
        nxt = site.chain_next(self.site_index) if site.chain is not None else None
        if nxt is None or not 0 <= nxt < self.table.sites:
            assert self.site_after is None, "site_after: a program whose site has the chain's relay"
            return []
        after = None
        if self.site_after is not None:
            assert self.site_place_pad and getattr(site, "split", False) and 0 <= self.site_after < self.table.sites
            assert self._site_dead_built
            root = site.noc[0]
            after = dict(
                index=int(self.site_after),
                offset=self.site_offset,
                sem=site.sem_base + sf.DEAD_SEM,
                root=root.x | (root.y << 16),
                status=self.t.word_address(tp.W_STATUS),
                limit=self.t.wait_limit,
            )
        elif getattr(self, "_site_dead_built", False) and os.environ.get("HY4_SITE_AFTER_WAIT", "second") == "all":
            # (the relay of a program whose site counts its hand-over waits for it with its one set of jobs too)
            root = site.noc[0]
            after = dict(
                index=None,
                offset=self.site_offset,
                sem=site.sem_base + sf.DEAD_SEM,
                root=root.x | (root.y << 16),
                status=self.t.word_address(tp.W_STATUS),
                limit=self.t.wait_limit,
            )
        return self._fetch().append_relay(
            desc,
            nxt,
            site.chain["address"],
            self.root_reduce,
            hold_us=self.chain_hold_us,
            stamps=self.fetch_stamps,
            # (the split attention site: the site cores' compute kernels wait for their pages: sem_stat's high half)
            done=site.sem_base + 1 if getattr(site, "split", False) else None,
            after=after,
        )

    def fetch_program(self, post=False, hold_us=0.0):
        """site_resident: the fetch of this layer's site data as a program of its own on the root (what fused/model
        runs inside P2): (io, MeshProgramDescriptor). After it the program(post) of the same layer finds its site's
        data in place."""
        assert self.site_resident
        self.program(post)  # (fixes site_offset)
        io, desc = self._fetch().own_descriptor(self.site_index, self.site_offset, hold_us=hold_us)
        mesh_desc = ttnn.MeshProgramDescriptor()
        root = ttnn.MeshCoordinate(*self.topo.root)
        mesh_desc[ttnn.MeshCoordinateRange(root, root)] = desc
        return io, mesh_desc

    def run_fetch(self, post=False):
        io, desc = self.fetch_program(post)
        (ttnn.experimental.prepare_generic_op if is_mock() else ttnn.generic_op)(io, desc)

    def layer_state(self):
        """layer_args: what set_layer left, to be put back with use() before another layer's descriptors are built."""
        op = self.op
        return dict(
            site_index=self.site_index,
            table=self.table,
            gamma=self.gamma,
            w_gate_up=self.w_gate_up,
            w_down=self.w_down,
            w_router=None if self.dense else op.w_router,
            bias_values=None if self.dense else list(op.bias_values),
            pre=getattr(self, "pre", None),
        )

    def use(self, state):
        assert self.layer_args, "one MlpLayer for many layers needs layer_args"
        self.site_index, self.table, self.gamma = state["site_index"], state["table"], state["gamma"]
        self.w_gate_up, self.w_down = state["w_gate_up"], state["w_down"]
        self.pre = state.get("pre")
        for one in (self.op, self.op_root):
            one.w_router, one.bias_values = state["w_router"], state["bias_values"]
        self._programs = {}

    def program(self, post=False):
        """(io tensors, MeshProgramDescriptor). post: the root's leading iHC pass also does the post-mix of the F in
        the site's F tensor (the sublayer before) with the coefficients of the pre before."""
        if post not in self._programs:
            mesh_desc = ttnn.MeshProgramDescriptor()
            io = []
            for coord in self.topo.chips:
                desc, chip_io = self._chip_program(coord, post)
                io += chip_io
                mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = desc
            io = self.t.io() + io + [self.f.io if hasattr(self.f, "offset") else self.f]
            unique = []
            for tensor in io:
                if tensor is not None and not any(tensor is u for u in unique):
                    unique.append(tensor)
            self._programs[post] = (unique, mesh_desc)
        return self._programs[post]

    def post_program(self):
        """The post-mix of the F this program left, alone, on the root: what the next program's leading iHC pass
        does first. (io, MeshProgramDescriptor)."""
        if "post" not in self._programs:
            io, desc = self.site.program(self.streams, f=self.f)
            if self.rows != L.ROWS:  # 16 rows (out_split): each site's post-mix of its own rows of F
                assert self.out_split, "16 rows, F as [16, 32] tiles: the post-mix is not built"
                s2 = self.site2_tensors
                io2, desc2 = self.site2.program(s2["streams"], f=s2["f"])
                desc.kernels = list(desc.kernels) + list(desc2.kernels)
                desc.cbs = list(desc.cbs) + list(desc2.cbs)
                desc.semaphores = list(desc.semaphores) + list(desc2.semaphores)
                io = io + io2
            mesh_desc = ttnn.MeshProgramDescriptor()
            root = ttnn.MeshCoordinate(*self.topo.root)
            mesh_desc[ttnn.MeshCoordinateRange(root, root)] = desc
            self._programs["post"] = (io, mesh_desc)
        return self._programs["post"]

    def run(self, post=False):
        io, desc = self.program(post)
        (ttnn.experimental.prepare_generic_op if is_mock() else ttnn.generic_op)(io, desc)

    def run_post(self):
        io, desc = self.post_program()
        (ttnn.experimental.prepare_generic_op if is_mock() else ttnn.generic_op)(io, desc)

    # ------------------------------------------------------------------------------------------ host side
    def _root_matrix(self, tensor):
        return ttnn.to_torch(ttnn.get_device_tensors(tensor)[self.topo.chip(self.topo.root)]).float()[0, 0]

    def set_streams(self, x):
        """[8, 4, 6144] -> the root's streams (written to every chip: only the root's are used). 16 rows
        ([16, 4, 6144]): rows 8..15 to the second site's streams (a tensor of this object's own; a caller's range
        of its arena is the caller's to write)."""
        assert x.shape[0] == self.rows, tuple(x.shape)
        pages = ihc_layout.streams_to_pages(x[: L.ROWS]).reshape(1, 1, 32, -1)
        ttnn.copy_host_to_device_tensor(replicated(self.mesh, pages, ttnn.float32, ttnn.TILE_LAYOUT), self.streams)
        if self.rows != L.ROWS:
            streams2 = self.site2_tensors["streams"]
            assert isinstance(streams2, ttnn.Tensor), "the second site's streams are the caller's range: write it there"
            pages = ihc_layout.streams_to_pages(x[L.ROWS :]).reshape(1, 1, 32, -1)
            ttnn.copy_host_to_device_tensor(replicated(self.mesh, pages, ttnn.float32, ttnn.TILE_LAYOUT), streams2)

    def set_rows(self, mask):
        """moe_kwargs row_mask=True: the rows that decode in the next passes, bit r = row r, to every chip's hub (it
        stays until the next call; all rows at construction). A row whose bit is clear picks no experts and its row
        of F is zero."""
        assert self.row_mask and 0 <= mask < 1 << self.rows, mask
        assert isinstance(
            self.op.rows, ttnn.Tensor
        ), "the mask word is the caller's buffer (hub_tensors): write it there"
        words = torch.full((1, 16), mask, dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(replicated(self.mesh, words, ttnn.uint32), self.op.rows)

    def set_f(self, f):
        """[8, 6144] -> the site's F tensor (the output of the sublayer before, for program(post=True)). 16 rows
        (out_split): rows 8..15 to the second site's (a tensor of this object's own)."""
        assert f.shape[0] == self.rows and (self.rows == L.ROWS or self.out_split), tuple(f.shape)
        pages = ihc_layout.rows_to_pages(f[: L.ROWS]).reshape(1, 1, 32, -1)
        ttnn.copy_host_to_device_tensor(replicated(self.mesh, pages, ttnn.bfloat16, ttnn.TILE_LAYOUT), self.f)
        if self.rows != L.ROWS:
            f2 = self.site2_tensors["f"]
            assert isinstance(f2, ttnn.Tensor), "the second site's F is the caller's range: write it there"
            pages = ihc_layout.rows_to_pages(f[L.ROWS :]).reshape(1, 1, 32, -1)
            ttnn.copy_host_to_device_tensor(replicated(self.mesh, pages, ttnn.bfloat16, ttnn.TILE_LAYOUT), f2)

    def read_streams(self):
        out = ihc_layout.pages_to_streams(self._root_matrix(self.streams))
        if self.rows != L.ROWS:
            out = torch.cat((out, ihc_layout.pages_to_streams(self._root_matrix(self.site2_tensors["streams"]))))
        return out

    def read_root(self):
        """What the root's site holds: y [8, 6144] fp32, 1 / RMS [8], x [8, 6144] (the BF16 it broadcast), F [8, 6144].
        16 rows: y, 1 / RMS and x of both sites ([16, ..]) and F [16, 6144] from its [16, 32] tiles."""
        rows = lambda t: ihc_layout.pages_to_rows(self._root_matrix(t))
        stat = ihc_layout.stat_from_page(self._root_matrix(self.site.stat)[:, :32])
        if self.rows == L.ROWS:
            return {"y": rows(self.y), "inv_rms": stat, "x": rows(self.xn), "f": rows(self.f)}
        s2 = self.site2_tensors
        stat2 = ihc_layout.stat_from_page(self._root_matrix(self.site2.stat)[:, :32])
        if self.out_split:
            f = torch.cat((rows(self.f), rows(s2["f"])))
        else:
            chip = self.topo.chip(self.topo.root)
            f = ttnn.to_torch(ttnn.get_device_tensors(self.f)[chip]).float().reshape(L.K_TILES, -1)
            f = L.from_row_tiles(f, self.rows)
        return {
            "y": torch.cat((rows(self.y), rows(s2["y"]))),
            "inv_rms": torch.cat((stat, stat2)),
            "x": torch.cat((rows(self.xn), rows(s2["xn"]))),
            "f": f,
        }

    def read_chip(self, coord):
        """A chip's hub buffers: x as it arrived [8, 6144], its partial output [8, 6144], the MoE piece's status
        words, the router's scores [8, 256] (sigmoid, FP32), picks [8, 8] and weights [8, 8]."""
        chip = self.topo.chip(coord)
        dev = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[chip])
        if self.arena is not None:  # x and the output are ranges of the arena on the hub core
            gx, gy = self.t.grid
            image = (
                dev(self.arena)
                .to(torch.int32)
                .numpy()
                .astype(np.uint32)
                .reshape(gx * gy, self._arena_bytes // 4)
                .view(np.uint8)
            )
            hub = image[self.op.hub.y * gx + self.op.hub.x]
            bf16 = lambda raw: torch.from_numpy(np.frombuffer(raw.tobytes(), dtype=np.int16).copy()).view(
                torch.bfloat16
            )
            rows = lambda off: bf16(hub[off : off + self.payload]).float().reshape(L.K_TILES, -1)
            x_rows, out_rows = rows(self._arena_hub[0]), rows(self._arena_hub[1])
        else:
            x_rows, out_rows = dev(self.op.x).float(), dev(self.op.out).float()
        out = {
            "x": L.from_row_tiles(x_rows, self.rows),
            "out": self.op.out_rows(out_rows) if self.rows != L.ROWS else L.from_row_tiles(out_rows, self.rows),
            "status": [int(v) & 0xFFFFFFFF for v in dev(self.op.status).flatten().tolist()],
        }
        if self.dense:
            return out
        # (shared_with: the buffers may be the larger set's; this set's rows and tiles are their first bytes)
        picks = (dev(self.op.picks).to(torch.int32) & 0xFFFF)[: self.rows]
        scores = dev(self.op.scores).float().flatten()[: self.op.router_cols * 32 * self.rows]
        return {
            **out,
            "scores": L.from_row_tiles(scores.reshape(self.op.router_cols, 32 * self.rows), self.rows),
            "ids": picks[:, :8],
            "weights": picks[:, 8:].contiguous().to(torch.int16).view(torch.bfloat16).float(),
        }

    def status(self) -> dict:
        """Everything that is not at rest after a run: the transport's words (Transport.status) and the MoE piece's
        status words 1..5 of every chip. Empty when the run completed."""
        out = dict(self.t.status())
        ttnn.synchronize_device(self.mesh)
        tensors = ttnn.get_device_tensors(self.op.status)
        for coord in self.topo.chips:
            words = [int(v) & 0xFFFFFFFF for v in ttnn.to_torch(tensors[self.topo.chip(coord)]).flatten().tolist()[:6]]
            if any(words[1:6]):
                out[(coord, "moe")] = [hex(w) for w in words[:6]]
        return out

    def reset(self):
        """After a run that left a status: the transport's words and both MoE instances' hand-over words to zero."""
        self.t.reset()
        for one in (self.op, self.op_root):
            words = one._core_words(self.w_gate_up, self.w_down).to(torch.int32)
            ttnn.copy_host_to_device_tensor(replicated(self.mesh, words, ttnn.uint32), one.sync)
        ttnn.synchronize_device(self.mesh)

    def l1_bytes(self) -> int:
        return ttnn.get_memory_view(self.mesh, ttnn.BufferType.L1).total_bytes_allocated_per_bank
