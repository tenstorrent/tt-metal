# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Whole Hy4-preview decoder layers for 8 token rows on the 8x4 mesh, several of them under one trace (PLAN.md has
the plan and the numbers; this builds it). A step of N layers is 3 N + 1 programs, every one a program of
fused/layer_attn or fused/layer_mlp, built by that piece's own code and unmodified:

    per layer   P1    root site: post-mix of the sublayer before (from the second layer on) + pre-mix and norm of the
                      attention site; X1, pre projections, Xa, query, X3
                P2    attention, X4, post projections, X5: the attention output F lands on the root's site cores
                MLP   root site: post-mix of the attention output + pre-mix and norm of the MLP site; X1', router and
                      experts (the dense FFN on layer 0), X6: the MLP output F lands on the root's site cores
    then        POST  root site alone: the post-mix of the last MLP output

What this module adds is the state the programs share and the per-layer state they are launched with:
  one iHC site     one IhcSite object, one streams tensor, one F, y and xn tensor for both halves and all layers; one
                   DRAM table of all sites (the site is a runtime argument)
  one arena        the attention's L1 arena also carries the MLP half's transport (staging and landings) and the MoE
                   hub's x and output buffers (on the hub core, which has no arena role in P1 / P2)
  per layer        attention: its three projection groups (streams in DRAM, 64 B of go words each), its sink tensor,
                   its gamma tensor, its site index and cache slot, swapped into the one AttnLayer before the layer's
                   descriptors are built: P1 and P2 are ONE program each for all layers, launched with each layer's
                   runtime arguments and buffer addresses (generic_op hashes neither).
                   MLP: an MlpLayer object of its own (two RoutedExperts: their sync words hold the stream addresses
                   and the sync tensor's address is a define, so it is one program per layer), sharing every hub
                   buffer but the router bias (and the dense layer's meta page).

The pieces are not edited. While an MlpLayer is constructed three names it uses are replaced (Stack._building):
layer_mlp.program.tp (so that every MlpLayer gets the one arena transport), layer_mlp.program.IhcSite (the shared
site) and moe.program.hub_tensor (the pool of hub buffers).

The full-indexer layers (Stack.set_indexer; PLAN.md section 53): a second AttnLayer, the full program set, on the
first one's arena (AttnLayer(host=)), and one Scan / TopkMergeHub / Cut of fused/indexer_scan and fused/merges. A
full layer's step is then P1 | scan | merge | cut | P2 | MLP (3 N + 3 F + 1 programs for F full layers): its P1
appends the step's latent row and index key and writes the scan's query, the cut writes THE selection table, and a
shared layer reads the table the full layer before it left. Without set_indexer every layer runs in the
shared-indexer form on a selection table the host wrote.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn
from models.experimental.hy4_preview.fused.layer_attn import program as A
from models.experimental.hy4_preview.fused.layer_common import transport as tp
from models.experimental.hy4_preview.fused.layer_common.sender import Sender
from models.experimental.hy4_preview.fused.layer_mlp import program as M
from models.experimental.hy4_preview.fused.model import hostwrites
from models.experimental.hy4_preview.fused.moe import layout as ML

KERNEL_DIR = Path(__file__).parent / "kernels"
ROWS = ML.ROWS
# (on since 2026-11-26 round two: the 6-layer step 3.169 -> 3.069 ms, tokens against the goldens unchanged:
# g50r_map_L6 / g50r_map_L6_aps, g50r_aps_dm6_P31; HY4_ATTN_PAIR_SUM=0: P2's sums slot by slot, as they were)
ATTN_PAIR_SUM_DEFAULT = "1"
# the attention half's two switches of 2026-11-26 afternoon (Stack: the fast defaults' append_stack; set_indexer's
# windowed merge), each with its environment switch. On since the 6-layer check of 16:20 UTC: golden prompt 31 224 of
# 256 tokens, logits pcc min 0.992737 mean 0.996725, control 240; prompt 3000 48 of 48, 0.995662 / 0.997141: every
# figure the same with and without them (g50x_dm6_P31_sw, g50x_dm6_P3000_sw / _base); the 6-layer step at the AgentX
# shape 2.970 -> 2.804 ms (g50x_map_L6_ring24 / g50x_map_L6_sw_ring24, both with a 24 KB longer kernel config ring).
ATTN_APPEND_STACK_DEFAULT = "1"
TOPK_WIN_DEFAULT = "1"
# the MLP program's site on resident data (fused/layer_mlp MlpLayer(site_resident=), site_fetch.py). On since
# 2026-11-26 17:50 UTC: one chip bit-equal with the fetching site (g50x_sr_equal_solo); the 6-layer model: golden
# prompts 31 and 3000 with the same tokens and logits (g50x_dm6_P31_res, g50x_dm6_P3000_res), the MLP program's site
# 35 -> 20 us, the step 2.787 -> 2.704 ms (g50x_map_L6_res_ring24). An MLP program of the Stack then needs its
# layer's P2 before it (step_programs / layer_programs give that order).
MLP_SITE_RESIDENT_DEFAULT = "1"
# the canary's words on the MLP half's sender core of a head (kernels/canary.cpp): row 0 the check inside P2, row 1
# the check inside the MLP program, rows 2 and 3 their scratch
CANARY_CORE = M.SENDER
C_CHECKS, C_FOUND, C_SEEN, C_TIMEOUTS, C_POLLS, C_RUNS = range(6)
HIDDEN = A.HIDDEN
PAYLOAD = A.PAYLOAD  # x and F: [8, 6144] BF16
# arena ranges the MLP half uses (the attention's own are in layer_attn/program.py)
MLP_STAGING, MLP_LANDING1 = A.A_STAGING, A.A_LANDING1  # sender / reduce cores


# ---- the kernel config ring (tests/test_launch_ring.py has the mechanism and the replay of the host's layout) ---------
# A Blackhole core's ring of kernel binaries and launch data lies between MEM_MAP_END (41,888) and the start of the
# worker L1: 70,688 B by default. The three programs of a layer need 80.5 KB of binaries, so on the default ring
# about every fourth launch of a pass's trace is recorded with a stall on the program directly before it (19 us in
# series with the pass, each). A mesh opened with ``worker_l1_size=worker_l1_size()`` has a ring RING_EXTRA bytes
# longer and every core RING_EXTRA bytes less allocatable L1.
DEFAULT_RING = 70_688
DEFAULT_WORKER_L1 = 1536 * 1024 - 41_888 - DEFAULT_RING  # 1,460,288
RING_EXTRA = 16_384


def worker_l1_size(extra=None) -> int:
    """What to open the 8x4 mesh with (ttnn.open_mesh_device(worker_l1_size=)) for a kernel config ring ``extra``
    bytes longer than the default (None: HY4_RING_EXTRA, else RING_EXTRA; 0: the default ring)."""
    extra = int(os.environ.get("HY4_RING_EXTRA", RING_EXTRA)) if extra is None else int(extra)
    assert extra >= 0 and extra % 64 == 0, extra
    return DEFAULT_WORKER_L1 - extra


def mlp_landing2(lay) -> int:
    """Where the MLP half's stage-2 landing starts in the arena of the root's reduce cores. Two of those cores have a
    role of the attention half whose arena words must be at rest between programs: (5, 8) is the post group's hub
    (its parameter page and status words) and (6, 8) the attention's sender (the zero page behind Xa's statistic
    tile). The stage-1 landing [0, a mesh row's parts) lies over data ranges of both (the post hub's x and output
    buffer, X1's / X5's staging), which P1 / P2 write before they read them; the stage-2 landing must start behind
    the post hub's status words (and with that behind Xa's and X3's staging on the sender core), where the sender
    core has only P2's staging slots. With the attention's own offset (98,304: its reduce cores are other cores) the
    8 slots of the root's stage 2 ran over [98,304, 196,608): the post hub's status words held F data after every
    MLP program (the hub zeroes them before its first wait and reads only its run counter there, and no post unit
    reads the parameter page's scales, so P2's results were right; a check of the words at rest was not)."""
    import os

    if os.environ.get("HY4_MLP_LANDING2") == "attn":  # (the placement as it was, for a run that shows the overlay)
        return lay.landing2
    return -(-max(lay.landing2, *mlp_landing2_floor(lay)) // 4096) * 4096


def mlp_landing2_floor(lay):
    """(the end of the post hub's status words, the end of X3's staging on the attention's sender core) of a layout."""
    from models.experimental.hy4_preview.fused.projections import program as PJ

    return lay.post_status + 4 * PJ.STATUS_WORDS, lay.x3 + lay.query_out * (lay.cap // lay.rows)


MLP_LANDING2 = 126_976  # mlp_landing2 of the 8-row layout
HUB_X, HUB_OUT = 0, PAYLOAD  # the MoE hub core


def is_mock() -> bool:
    return tp.is_mock()


class Alias:
    """A buffer that is a range of the arena on one core: what a piece asks of a hub tensor when it only builds
    descriptors is its address."""

    def __init__(self, address: int, nbytes: int):
        self.address, self.nbytes = int(address), int(nbytes)

    def buffer_address(self) -> int:
        return self.address


def sanity_program(mesh_device, buffer):
    """A program that cannot stall anything: the canary kernel alone on one core of every chip, with a condition that
    is met at once and no counter to read (data movement, one NoC read inside the chip). ``buffer``: a 256-byte uint32
    L1 buffer on CANARY_CORE (tp.core_buffer(mesh, [CANARY_CORE], 256, ttnn.uint32, width=16)). (io, descriptor).
    After it every chip's word 5 (runs) and word 0 (checks) of the buffer's row 2 have gone up by one."""
    base = tp.address(buffer)
    noc = mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(*CANARY_CORE))
    mesh_desc = ttnn.MeshProgramDescriptor()
    x, y = CANARY_CORE
    rows, cols = tuple(mesh_device.shape)
    for coord in [(r, c) for r in range(rows) for c in range(cols)]:
        rt = ttnn.RuntimeArgs()
        rt[x][y] = [noc.x | (noc.y << 16), base + 192, 0, 4, base + 128, base + 224, 0]
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "canary.cpp"),
            core_ranges=tp.core_set([CANARY_CORE]),
            compile_time_args=[],
            runtime_args=rt,
            defines=[],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        desc = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[])
        mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = desc
    return [buffer, buffer], mesh_desc  # (generic_op wants an input and an output tensor)


def sanity_counts(buffer):
    """Per chip (checks, runs) of the sanity program's words."""
    out = []
    for t in ttnn.get_device_tensors(buffer):
        words = (ttnn.to_torch(t).to(torch.int64) & 0xFFFFFFFF).reshape(-1, 16)
        out.append((int(words[2][0]), int(words[2][5])))
    return out


@dataclass
class LayerState:
    """What one layer's three programs are launched with."""

    key: object
    attn: object  # AttnLayer.layer_set(): its projection groups, sink peer, site index, cache slot
    site_attn: int
    site_mlp: int
    cache_layer: int
    mlp: object  # the MlpLayer of the layer's kind
    mlp_state: dict  # MlpLayer.layer_state()
    sel: object = None  # the layer's own selection table (DRAM; None: the one set_cache gave)
    a: object = None  # the AttnLayer (program set) its P1 and P2 are built with (None: the Stack's first)
    full: bool = False  # a full-indexer layer: P1 | scan | merge | cut | P2 | MLP (Stack.set_indexer)
    rank: int = 0  # a full layer's rank among the key store's layer slots of a user
    # Stack(rows16=True): the layer in the 16-row program sets (None: it has none: a dense or a full-indexer layer)
    attn16: object = None  # the 16-row AttnLayer's layer_set()
    mlp16: object = None  # the 16-row MlpLayer (launched with mlp_state: the same streams, router, site)
    # a dense FFN layer in a 16-row pass: the 8-row dense program twice, ``mlp`` on the first site (token rows 0..7)
    # and this one on the second (rows 8..15): the same streams, another site and another placement on the root
    dense2: object = None
    dense2_state: dict = None
    # the per-layer hook of a layer group (spec hy4_specs/dfly2_device_spec.md 3.4 R5; a DFly2 draft layer, fused/dfly2
    # section.py): applied by Stack._use before the layer's P1 and P2 are built. None for every backbone layer, whose
    # descriptors are then the ones they were.
    source: object = None  # (starts page, source page) of P2's SOURCE form (AttnLayer.set_source); None: the table
    latent_eps: float = None  # the eps of the layer's latent norms (append's kv norm, query units); None: the set's


class Stack:
    """The shared state and the layers. ``chips`` / ``virtual``: as AttnLayer's (bring-up on one chip). ``attn``: an
    AttnLayer that exists already (a test case of fused/layer_attn built it); else one is made with ``attn_kwargs``."""

    def __init__(
        self,
        mesh_device,
        chips=None,
        attn=None,
        fidelity="recommended",
        moe_fidelity="p02",
        timing=False,
        wait_limit=30_000_000,
        attn_kwargs=None,
        alias_hub=True,
        canary=True,
        parse_only=False,
        mlp_split="tp32",
        moe_defines=(),
        rows16=False,
    ):
        """rows16: TWO program sets on one layout, chosen per pass (layer_programs / step_programs(rows=)): the
        16-row sets (fused/layer_attn AttnLayer(rows=16), fused/layer_mlp MlpLayer(rows=16)) and the 8-row sets built
        on their layout (AttnLayer(host=), MlpLayer(shared_with=) with the MoE's large buffers per role). The arena,
        the site, the words and every range are the 16-row layout's; ``self.a`` stays the 8-row attention set, so
        everything that addresses the 8-row step works as before. What a 16-row pass can run today is in
        layer_programs. False (default): the Stack as it was, nothing built or laid out differently.
        canary: the heads but the root carry kernels/canary.cpp in P2 and in the MLP program (read_canary).
        parse_only: every sender of the three programs is built parse-only (it writes its argument table as it read
        it to a page and sends nothing; the other kernels run into their bounded waits): ``attn_kwargs`` must then
        hold parse_only=True for the attention half; check_parsed compares the pages.
        mlp_split: the MoE layers' expert layout (MlpLayer(split=): "tp32" or "tp8g4", fused/layer_mlp/PLAN.md section
        15); the dense FFN of layer 0 keeps tp32."""
        self.mlp_split = mlp_split
        # (compile-time defines of the MoE layers' kernels, e.g. HY4_GATE_UP_SHARED: every MoE layer's gate | up
        # stream is then in the order the prefill stack's views read; the dense FFN's program does not get them)
        self.moe_defines = tuple(moe_defines)
        assert M.SITE == A.SITE, "the two halves place the root's site differently"
        assert M.PAYLOAD == A.PAYLOAD
        self.mesh = mesh_device
        self.moe_fidelity, self.timing, self.wait_limit = moe_fidelity, timing, int(wait_limit)
        # every host write into an L1 tensor from here on is registered (hostwrites.py): the restore list after
        # something else wrote over the step's L1. (An AttnLayer handed in was built before: its tensors show up as
        # unregistered.)
        self.hw = hostwrites.install(mesh_device)
        if attn is None:
            # (sink_args: a layer's sink peer is 8 runtime arguments of the merge cores' kernel, no L1 tensor.
            # fixed_order: X4's merge cores take their partners' partials in index order, so that a replay of the
            # same trace gives the same bits: the configuration of record; HY4_FIXED_ORDER=0 for the arrival order)
            import os

            defaults = dict(sink_args=True, fixed_order=os.environ.get("HY4_FIXED_ORDER", "1") != "0")
            # (rows16: the attention sets as the attention half has run them on a 16-row layout, without the
            # switches below, until they are proven there: pass them in attn_kwargs to turn them on)
            if os.environ.get("HY4_ATTN_FAST", "1") != "0" and not rows16:
                # (the attention half's switches of 2026-11-26, each measured on 32 chips: whole-stream rings, X4's
                # column order rotated, query pages assembled while X3 lands, the query and post groups' hand-overs
                # by unicasts, the next attention site's data fetched by the MLP program's site: the half 280.7 ->
                # 226.1 us in this configuration, a 78-layer step 43.9 -> 38.9 ms. HY4_ATTN_FAST=0: as before)
                defaults.update(
                    proj_ring="all",
                    col_order="rot",
                    early_queries=True,
                    act_unicast=True,
                    post_unicast=True,
                    site_chain=True,
                    # (the lane-sum fold of Xa's statistic tiles: the half 226.4 -> 219.4 us, the attention
                    # implementer's ladder to 32 chips; an 8-row layout only; HY4_ATTN_LANE_FOLD=0: without it)
                    lane_fold=os.environ.get("HY4_ATTN_LANE_FOLD", "1") != "0",
                    # (the latent append's multiplies and FP8 cast on 4 stacked tiles: bit-equal rows by
                    # construction, the attention implementer's ladder to 32 chips, the half with the append 237.9
                    # -> 230.4 us; HY4_ATTN_APPEND_STACK=0: without it)
                    append_stack=os.environ.get("HY4_ATTN_APPEND_STACK", ATTN_APPEND_STACK_DEFAULT) != "0",
                )
            self._attn_kwargs = dict(
                chips=chips,
                fidelity=fidelity,
                timing=timing,
                wait_limit=wait_limit,
                **dict(defaults, **(attn_kwargs or {})),
            )
            if rows16:
                # the 16-row layer holds the layout (arena, words, site); the 8-row program set is its second set
                self.a16 = A.AttnLayer(mesh_device, rows=2 * ROWS, **self._attn_kwargs)
                attn = A.AttnLayer(mesh_device, host=self.a16, **self._attn_kwargs)
            else:
                attn = A.AttnLayer(mesh_device, **self._attn_kwargs)
        else:
            assert not rows16, "rows16: the Stack makes both attention sets"
            self._attn_kwargs = None
        self.a = attn
        self.rows16 = bool(rows16)
        if not rows16:
            self.a16 = None
        # the attention half's X5 through the reduce's pair sums (fused/layer_common Transport(pair_sum=): this
        # half's kernels on the attention's transport, as MlpLayer sets them on the MLP's): the root's stage-2 sum
        # of P2 is 13.4 us from "landed" to "F written" slot by slot (g50r_map_L6) against 1.4 us in the MLP program.
        # HY4_ATTN_PAIR_SUM=1 / 0.
        self.attn_pair_sum = os.environ.get("HY4_ATTN_PAIR_SUM", ATTN_PAIR_SUM_DEFAULT) != "0"
        for one in (self.a, self.a16):
            if one is not None and self._attn_kwargs is not None:
                one.t.pair_sum = self.attn_pair_sum
        # the MLP half's ranges of the arena and its reduce cores: the module's constants on the 8-row layout; on
        # the 16-row layout the same starts with the 16-row payload (x and out of both sets from the same offsets)
        lay = attn.lay
        self.mlp_ranges = {"staging": lay.staging, "landing1": lay.landing1, "landing2": mlp_landing2(lay)}
        self.hub_x, self.hub_out = HUB_X, (M.PAYLOAD16 if rows16 else HUB_OUT)
        # (HY4_MLP_ROLE_BUFFERS=1 on the 8-row layout: the MoE's large buffers per role, fused/layer_mlp moe_defaults;
        # a head's reduce cores are then the ones outside the down columns, as on the 16-row layout)
        self.mlp_role_buffers = bool(M.moe_defaults(arena=True).get("role_buffers"))
        # MlpLayer(site_resident=True) (HY4_MLP_SITE_RESIDENT=1): us the fetch of the MLP site's data waits after
        # P2's launch on the root (the root's row readers and post units read DRAM at P2's start; the fetch has
        # until P2's end). HY4_MLP_SITE_FETCH_HOLD_US.
        self.site_fetch_hold_us = float(os.environ.get("HY4_MLP_SITE_FETCH_HOLD_US", "30"))
        # (with the attention's site chain only: the resident form names its buffers through the chain's ranges, and
        # the next attention site's fetch moves from the MLP site's tail to the root's reduce cores)
        self.mlp_site_resident = (
            not rows16
            and not parse_only
            and bool(getattr(attn, "site_chain", False))
            and os.environ.get("HY4_MLP_SITE_RESIDENT", MLP_SITE_RESIDENT_DEFAULT) != "0"
        )
        self.mlp_reduce = list(M.REDUCE16 if rows16 or self.mlp_role_buffers else M.REDUCE)
        self.arena_bytes = lay.arena
        assert rows16 or (self.mlp_ranges, self.arena_bytes) == (
            {
                "staging": MLP_STAGING,
                "landing1": MLP_LANDING1,
                "landing2": MLP_LANDING2 if self.mlp_ranges["landing2"] != lay.landing2 else A.A_LANDING2,
            },
            A.ARENA_BYTES,
        )
        self.mt16 = self.mlp16 = self.dense2 = None
        # the full-indexer layers' program set and the selection chain (set_indexer). None: every layer runs in the
        # shared-indexer form on a selection the host wrote.
        self.af = self.scan = self.cut = self.merge = self.keys = None
        self.full_layers = 0
        self._sel = None
        self._sel_descs = {}
        # the arena is scratch (fused/layer_attn PLAN.md: every data range is written by a step before the step reads
        # it; this model's PLAN.md section 26, run A2, is the evidence) but the ranges that must be zero at rest
        self.declare_arena()
        self.chips = None if attn.topo.whole_mesh else list(attn.topo.chips)
        self.topo = attn.topo
        self.site = attn.site
        self.alias_hub = alias_hub
        self.hub = None  # the MoE hub core (the same on every chip and for both MlpLayers)
        self.mt = None  # the MLP half's transport, on the arena
        self.table = None
        self.layers = []  # LayerState, in the order they run
        self.parse_only = parse_only
        assert parse_only == bool(attn.parse_only), "parse_only: both halves or neither"
        self.mparse = (
            tp.core_buffer(mesh_device, [M.SENDER], Sender.PARSE_PAGE_BYTES, ttnn.uint32) if parse_only else None
        )
        heads = [c for c in self.topo.chips if self.topo.is_head(c) and c != self.topo.root]
        self.canary = (
            tp.core_buffer(mesh_device, [CANARY_CORE], 256, ttnn.uint32, width=16) if canary and heads else None
        )
        self.canary_limit = max(1000, self.wait_limit // 50)  # polls of about 0.5 us
        ttnn.synchronize_device(mesh_device)
        self.mlps = {}  # dense -> the MlpLayer of that kind: one object for all layers of the kind
        self._go = {}
        self._current = None
        ttnn.synchronize_device(mesh_device)
        self._check_ranges()

    # ------------------------------------------------------------------------------------------ construction
    def _check_ranges(self):
        """The arena ranges of the MLP half against the arena and against each other (PLAN.md section 2)."""
        rows, cols = self.topo.mesh_shape
        parts = len(self.mlp_reduce)
        r, arena = self.mlp_ranges, self.arena_bytes
        lay = self.a.lay
        # the root's stage-2 landing: clear of the post hub's parameter page and status words and of Xa's and X3's
        # staging on the attention's sender core (both are reduce cores of the root: mlp_landing2)
        post_end, x3_end = mlp_landing2_floor(lay)
        if r["landing2"] != lay.landing2:  # (HY4_MLP_LANDING2=attn: the overlay, on purpose)
            assert r["landing2"] >= post_end or A.POST_HUB not in M.ROOT_REDUCE
            assert r["landing2"] >= x3_end or A.SENDER not in M.ROOT_REDUCE
        for payload in (PAYLOAD, M.PAYLOAD16) if self.rows16 else (PAYLOAD,):
            part = payload // parts
            assert r["staging"] + payload <= arena
            assert r["landing1"] + cols * part <= r["landing2"] and r["landing2"] + rows * part <= arena
            assert self.hub_x + payload <= self.hub_out and self.hub_out + payload <= arena, (payload, arena)
        mlp_cores = {M.SENDER} | set(self.mlp_reduce) | set(M.ROOT_REDUCE)
        assert len(mlp_cores) == 1 + 2 * parts, "the MLP half's sender and reduce cores are not distinct"

    def _transport(self, mesh_device, topo, hub, x):
        """The MLP half's transport: ONE, on the attention's arena (MlpLayer(transport=...))."""
        a = self.a
        assert self.hub in (None, tuple(hub)), f"MoE hub core {hub}, the other MlpLayer's is {self.hub}"
        self.hub = tuple(hub)
        assert self.hub not in (
            {M.SENDER} | set(self.mlp_reduce) | set(M.ROOT_REDUCE) | {A.SENDER} | set(A.MERGE) | set(A.REDUCE)
        )
        if self.mt is None:
            self.mt = tp.Transport(
                mesh_device,
                topo,
                hub,
                M.SENDER,
                self.mlp_reduce,
                M.PAYLOAD,
                root_reduce_cores=M.ROOT_REDUCE,
                wait_limit=self.wait_limit,
                timing=self.timing,
                arena=(a.arena, dict(self.mlp_ranges)),
                x_address=x.buffer_address(),
                parse_page=tp.address(self.mparse) if self.parse_only else None,
            )
        assert x.buffer_address() == self.mt.x_address
        return self.mt

    def _transport16(self, mesh_device, topo, hub, x):
        """rows16: the 16-row MLP program's transport, on the same arena ranges with the 16-row payload."""
        assert self.hub in (None, tuple(hub))
        self.hub = tuple(hub)
        if self.mt16 is None:
            self.mt16 = tp.Transport(
                mesh_device,
                topo,
                hub,
                M.SENDER,
                M.REDUCE16,
                M.PAYLOAD16,
                root_reduce_cores=M.ROOT_REDUCE,
                wait_limit=self.wait_limit,
                timing=self.timing,
                arena=(self.a16.arena, dict(self.mlp_ranges)),
                x_address=x.buffer_address(),
            )
        assert x.buffer_address() == self.mt16.x_address
        return self.mt16

    def _mlp16(self):
        """rows16: the 16-row MlpLayer of the MoE layers (one object for all of them): the 16-row attention layer's
        site and second site, the arena's ranges, F as each site's own rows (MlpLayer out_split: the first site's F
        tensor is the 8-row sets' own; the second site's F rows are a tensor of the MlpLayer's until the attention
        layout has a range for them)."""
        if self.mlp16 is None:
            a16 = self.a16
            v = a16.site2_views
            kwargs = {} if self.moe_fidelity in (None, "custom_mm") else {"fidelity": self.moe_fidelity}
            hub = {
                "x": Alias(a16.at(self.hub_x), M.PAYLOAD16),
                "out": Alias(a16.at(self.hub_out), M.PAYLOAD16),
            }
            self.mlp16 = M.MlpLayer(
                self.mesh,
                chips=self.chips,
                rows=2 * ROWS,
                timing=self.timing,
                wait_limit=self.wait_limit,
                moe_kwargs=kwargs,
                layer_args=True,
                site=self.site,
                site_tensors=dict(streams=a16.streams, f=a16.site_f, y=a16.y, xn=a16.xn),
                site2=a16.site2,
                # (F of token rows 8..15: the second site's range of the arena, where P2 at 16 rows leaves the
                # attention's and this program leaves its own: each site's leading post-mix reads its rows there)
                site2_tensors=dict(streams=v["x"], y=v["y"], xn=v["xn"], f=v["f"]),
                transport=self._transport16,
                hub_tensors=hub,
                split=self.mlp_split,
                **({} if not self.moe_defines else {"moe_defines": list(self.moe_defines)}),
            )
            self._mlp16_ready = False
        return self.mlp16

    def _dense2(self):
        """rows16: the dense FFN's 8-row program on the SECOND site (one object for every dense layer): the 8-row
        MLP transport and hub ranges, the second site of the 16-row layout and its rows (ranges of the arena) as the
        program's site, the root's placement clear of the second site's cores, the chips' words the first dense
        MlpLayer's. In a 16-row pass a dense layer's MLP half is the first dense program (token rows 0..7, the first
        site) and then this one (rows 8..15): the dense FFN has no routing to share between the rows, so the cost
        of the second program is one more pass over layer 0's streams."""
        if self.dense2 is None:
            first, a16, a = self._mlp(True), self.a16, self.a
            v = a16.site2_views
            kwargs = {} if self.moe_fidelity in (None, "custom_mm") else {"fidelity": self.moe_fidelity}
            self.dense2 = M.MlpLayer(
                self.mesh,
                chips=self.chips,
                dense=True,
                timing=self.timing,
                wait_limit=self.wait_limit,
                moe_kwargs=kwargs,
                layer_args=True,
                site=a16.site2,
                site_tensors=dict(streams=v["x"], f=v["f"], y=v["y"], xn=v["xn"]),
                transport=self._transport,
                hub_tensors={"x": Alias(a.at(self.hub_x), PAYLOAD), "out": Alias(a.at(self.hub_out), PAYLOAD)},
                split="tp32",
                shared_with=first,
                root_free=[(c.x, c.y) for c in a16.site2.cores],
            )
        return self.dense2

    def _mlp(self, dense: bool):
        """The MlpLayer of a kind (MoE / dense FFN): one object for every layer of that kind (layer_args), on the
        shared site state, the arena transport and the hub's x / output as arena ranges."""
        if dense not in self.mlps:
            a = self.a
            kwargs = {} if self.moe_fidelity in (None, "custom_mm") else {"fidelity": self.moe_fidelity}
            hub = {}
            if self.alias_hub:
                hub = {"x": Alias(a.at(self.hub_x), PAYLOAD), "out": Alias(a.at(self.hub_out), PAYLOAD)}
            extra = {}
            if self.rows16 and not dense:
                # the 8-row MoE set on the 16-row layout: the large buffers per role (its whole-grid buffers do not
                # fit beside the 16-row layout's tensors), the chips' hand-over words and row buffers the 16-row set's
                assert self.alias_hub
                kwargs = dict(kwargs, role_buffers=True)
                extra = dict(shared_with=self._mlp16())
            self.mlps[dense] = M.MlpLayer(
                self.mesh,
                chips=self.chips,
                dense=dense,
                timing=self.timing,
                wait_limit=self.wait_limit,
                moe_kwargs=kwargs,
                layer_args=True,
                site=self.site,
                site_tensors=dict(streams=a.streams, f=a.f, y=a.y, xn=a.xn),
                transport=self._transport,
                hub_tensors=hub,
                split="tp32" if dense else self.mlp_split,
                # (the MLP program's site on resident data, its fetch riding in the layer's P2: _site_fetch_in_p2; an
                # 8-row layout only; HY4_MLP_SITE_RESIDENT=0: the site fetches at its start, as it did)
                site_resident=self.mlp_site_resident,
                **({} if dense or not self.moe_defines else {"moe_defines": list(self.moe_defines)}),
                **extra,
            )
        return self.mlps[dense]

    def set_sites(self, sites, gammas):
        """Every iHC site of the layers, [(fn, base, scale), ...], and per site the weight of the norm that follows
        its pre-mix: one DRAM table; a layer names its two sites by index."""
        self.table = self.site.site_table(sites, gammas=gammas)
        ttnn.synchronize_device(self.mesh)

    def add_layer(
        self,
        key,
        lw,
        sink,
        site_attn,
        site_mlp,
        cache_layer=0,
        dense=False,
        router_weight=None,
        router_bias=None,
        streams=None,
        moe_layer=None,
        source=None,
        latent_eps=None,
        sel=None,
    ):
        """One layer: ``lw`` the attention's projections (projections/layout.py layer_weights, gamma not folded),
        ``sink`` [64], the layer's two site indices (into set_sites' table: sites and norm weights), its slot in the
        KV storage; the MLP half: the dense FFN or router weight [256, 6144] and bias [256], and the expert streams
        (default: the prepared files of checkpoint layer ``moe_layer``). ``lw`` / ``sink`` None: what the AttnLayer
        holds already (a test case of fused/layer_attn set it) is this layer's.
        Nothing of a layer stays in L1: its projection streams, expert streams and router weight are DRAM tensors
        whose addresses go into the launches' runtime arguments, its bias and sink peer are runtime arguments, its
        norms' weights are in the site table.
        The per-layer hook (spec 3.4 R5; a DFly2 draft layer; all three None for every backbone layer): ``source``
        (starts page, source page): P2 in the SOURCE form (AttnLayer.set_source) on ``sel``, the layer's own
        selection table (LayerState.sel); ``latent_eps``: the eps of the layer's two latent norms when it is not the
        program set's (its query group's units built with that HY4P_NORM_EPS, its append's kv norm with it:
        AttnLayer.set_weights(latent_eps=))."""
        assert self.table is not None, "set_sites first"
        assert source is None or (len(source) == 2 and lw is not None and not lw.full), "source: a shared-indexer layer"
        # a full-indexer layer (its weights carry the indexer's: projections/layout.py layer_weights(.., indexer)) is
        # built with the full program set; its rank in the key store is its place among the full layers
        full = lw is not None and bool(lw.full)
        assert not full or self.af is not None, "a full-indexer layer: set_indexer first"
        a = self.af if full else self.a
        rank = sum(1 for state in self.layers if state.full)
        # rows16: a shared-indexer layer is also the 16-row attention set's (its weights first: the 8-row set, given
        # the same object, then reads the 16-row set's streams)
        a16 = self.a16 if (self.a16 is not None and lw is not None and not full) else None
        if a16 is not None:
            a16.set_weights(lw, free=False)
            for name in ("pre", "query", "post"):
                prog = getattr(a16, name)
                if (16, name) in self._go:
                    ttnn.deallocate(prog.go)
                    prog.go = self._go[(16, name)]
                else:
                    self._go[(16, name)] = prog.go
            if sink is not None:
                a16.set_sink(sink, new=not a16.sink_args and any(state.attn16 is not None for state in self.layers))
            a16.gamma, a16.table, a16.site_index, a16.cache_layer = None, self.table, site_attn, int(cache_layer)
        if lw is not None:
            # (the layer before's groups and kv norm weight belong to its set; latent_eps: this layer's own, R5)
            a.set_weights(lw, free=False, **({} if latent_eps is None else {"latent_eps": float(latent_eps)}))
            if latent_eps is not None:  # (the set's again: Stack._use gives the layer its own before a build)
                a.kv_norm_eps = a.latent_eps
            for name in ("pre", "query", "post"):  # one set of go words per group for all layers of a program set
                prog = getattr(a, name)
                if (full, name) in self._go:
                    ttnn.deallocate(prog.go)
                    prog.go = self._go[(full, name)]
                else:
                    self._go[(full, name)] = prog.go
        if full:
            assert rank < self.full_layers, f"the key store has {self.full_layers} layer slots a user"
            a.set_key_rank(rank)
        if sink is not None:
            # (the argument form keeps only the peer's values; the tensor form gets a tensor per layer)
            a.set_sink(sink, new=not a.sink_args and any(state.a is a for state in self.layers))
        m = self._mlp(dense)
        m.set_layer(
            key if moe_layer is None else moe_layer,
            None,
            site_mlp,
            None,
            router_weight,
            router_bias,
            streams=streams,
            table=self.table,
        )
        a.gamma, a.table, a.site_index, a.cache_layer = (
            None,
            self.table,
            site_attn,
            int(cache_layer),
        )  # (gamma: site table)
        state = LayerState(
            key,
            a.layer_set(),
            site_attn,
            site_mlp,
            int(cache_layer),
            m,
            m.layer_state(),
            sel=sel,
            a=a,
            full=full,
            rank=rank,
            source=None if source is None else tuple(source),
            latent_eps=None if latent_eps is None else float(latent_eps),
        )
        if a16 is not None and not dense:
            # the 16-row sets of the layer: the 16-row MlpLayer is launched with the 8-row one's layer state (the
            # same DRAM streams and router weight, the same bias and site); its root's hand-over words once
            state.attn16, state.mlp16 = a16.layer_set(), self._mlp16()
            if not self._mlp16_ready:
                state.mlp16.use(state.mlp_state)
                state.mlp16.reset()
                self._mlp16_ready = True
        elif a16 is not None:
            # a dense layer in a 16-row pass: the 16-row attention set and the dense program on each site in turn
            # (the second one's meta page and its root's words written here, on the first one's streams)
            state.attn16, state.dense2 = a16.layer_set(), self._dense2()
            state.dense2.set_layer(
                key if moe_layer is None else moe_layer,
                None,
                site_mlp,
                None,
                None,
                None,
                streams=[m.w_gate_up, m.w_down],
                table=self.table,
            )
            state.dense2_state = state.dense2.layer_state()
        self.layers.append(state)
        ttnn.synchronize_device(self.mesh)
        return state

    def set_cache16(self, cfg, kv, sel, keep_out=False):
        """rows16: the KV storage and the selection table of the 16-row attention set (a SparseMlaConfig of 16
        users; the caller's storage: the same packed rows as set_cache's, or another)."""
        self.a16.set_cache(cfg, kv, sel, 0, keep_out=keep_out)

    def set_cache(self, cfg, kv, sel=None, keep_out=False):
        """The KV storage and the selection table of every layer. A layer whose selection is its own (a context above
        the top-k: the picks differ between full-indexer layers) carries it as LayerState.sel. With set_indexer the
        selection of EVERY layer is the cut's table (a shared layer reads what the full layer before it left) and
        ``sel`` is not given."""
        a, af = self.a, self.af
        if af is not None:
            assert sel is None or sel is self.cut.table, "with set_indexer the selection is the cut's table"
            sel = self.cut.table
        a.set_cache(cfg, kv, sel, 0, keep_out=keep_out)
        if af is not None:
            # (ONE sparse attention for both program sets: one set of global semaphores, one q / out tensor)
            af.sm, af.q, af.out = a.sm, a.q, a.out
            af.set_cache(cfg, kv, sel, 0, keep_out=keep_out)
            assert af.sm is a.sm
        self._sel = sel

    def set_indexer(self, keys, full_layers, bits=(6, 5, 5), key_slots=None, stripe_rows=None):
        """The full-indexer layers in the step (PLAN.md sections 52, 53). Before the first add_layer.

        keys: the index-key store, per chip [8 users x full_layers, 1, stripe rows, 128] BFP8 tiles (indexer_scan
        key_memory_config; slot = user * full_layers + rank), striped as the model stripes a conversation (128
        positions a chip and turn).
        key_slots (None: the store above, 8 slots): K: the store is [K x full_layers, 1, cap * 256, 128], a pool
        of K x cap frames read and appended through the rows' frame tables ONLY (the scan and the key append with
        frame tables: DecodeModel(tables=True)); no row has a slot of its own and the rows start on pool frame r
        (kv_store/frames.py Store.start_tables). With a frame-major pool (``cap == 1``, shape
        ``[pool_frames * full_layers, 1, 256, 128]``), pass ``stripe_rows`` explicitly as the longest conversation's
        stripe rows (``max_positions // 32``).
        What this makes:
          af      a SECOND program set, AttnLayer(full=True, index_query=True, host=the first), with the first one's
                  arguments: it uses the first's arena, words, site and streams, and (aliased here) its RoPE tiles,
                  cos / sin tensor, positions and latent frame tables, so that a pass's inputs are written ONCE
                  (set_positions, set_rope). Its own: its transport's words, its groups' go words, the key store's
                  frame tables, the Hadamard matrix.
          scan, merge, cut    ONE of each for all full layers (fused/indexer_scan Scan and Cut, fused/merges
                  TopkMergeHub): a full layer's P1 writes the scan's query and multipliers and appends the step's
                  key, the scan reads the layer's slots (a descriptor per rank: runtime arguments), the cut writes
                  THE selection table, which P2 of that layer and of the shared layers behind it read.
        The append is on in both sets (every layer writes the step's latent row; a full layer also its key)."""
        from models.experimental.hy4_preview.fused.indexer_scan import indexer_scan as isc
        from models.experimental.hy4_preview.fused.merges import topk_merge as tm

        a = self.a
        assert self._attn_kwargs is not None, "set_indexer: the Stack makes both program sets"
        assert a.append is not None, "the full-indexer form: Stack(attn_kwargs=dict(append=...)): every layer appends"
        assert not self.layers and self.af is None and self.topo.whole_mesh
        slots, _, key_rows, dim = tuple(keys.shape)
        scan_stripe_rows = key_rows if stripe_rows is None else int(stripe_rows)
        paged = key_slots is not None or key_rows != scan_stripe_rows
        key_geometry, key_tables, scan_frames = None, None, {}
        if not paged:
            assert slots == ROWS * full_layers and dim == isc.KEY_DIM, (tuple(keys.shape), full_layers)
        else:
            from models.experimental.hy4_preview.fused.kv_store import frames as kv_frames

            assert dim == isc.KEY_DIM and (key_slots is None or slots == int(key_slots) * full_layers), (
                tuple(keys.shape),
                full_layers,
                key_slots,
            )
            assert (
                isc.FRAMES_DEFAULT
                and key_rows % kv_frames.FRAME_ROWS == 0
                and scan_stripe_rows % kv_frames.FRAME_ROWS == 0
            ), "a paged key store: frame tables and whole-frame stripe rows"
            kind = kv_frames.Kind("index", int(full_layers), isc.KEY_DIM, isc.KEY_BLOCK_BYTES, 0)
            store = kv_frames.Store.of(kind, tuple(keys.shape))
            key_geometry = store.geometry
            key_tables = store.start_tables(ROWS)
            scan_frames = dict(frames=(key_geometry, 0), tables=key_tables)
        self.af = af = A.AttnLayer(self.mesh, full=True, index_query=True, host=a, **self._attn_kwargs)
        self.declare_arena()  # (the full set's ranges at rest, should they differ from the first set's)
        af.t.pair_sum = self.attn_pair_sum
        for name in ("rope", "cs", "positions"):
            ttnn.deallocate(getattr(af, name))
            setattr(af, name, getattr(a, name))
        ttnn.deallocate(af.frames.tensor)
        af.frames = a.frames
        self.keys, self.full_layers = keys, int(full_layers)
        cfg = isc.ScanConfig(
            users=ROWS,
            stripe_rows=scan_stripe_rows,
            num_chips=len(self.topo.chips),
            chip_block=128,
            mode="tree",
            query_rows=True,
        )
        self.scan = isc.Scan(self.mesh, cfg, keys, [u * self.full_layers for u in range(ROWS)], **scan_frames)
        if self.timing:
            # (the timing build: the scan's and the cut's stamps, 16 words a core: tests/test_step_map.py)
            self.sel_stamps = tp.core_buffer(self.mesh, tp.grid_set(self.mesh), 64, ttnn.uint32, width=16)
            self.scan.stamps = tp.address(self.sel_stamps)
        self.cut = isc.Cut(self.scan)
        # (the full-indexer layers' merge in two rounds, the first at the thresholds of two windows of 2048 keys:
        # fused/merges TopkMergeHub(windows=True), the attention implementer's: on real consecutive tokens at 6
        # layers 9,015 merges a chip without one cut outside the windows, tokens and logits identical, the
        # full-indexer half 365.9 -> 354.9 us. HY4_TOPK_WIN=0: the three rounds of ``bits``)
        self.topk_win = os.environ.get("HY4_TOPK_WIN", TOPK_WIN_DEFAULT) != "0"
        # HY4_SEL_ONE=1 (off by default): a full layer's scan, merge and cut as ONE program between its P1 and its P2
        # (selection_programs): two launches fewer, and the survivor goes from the scan's root core of a user
        # straight into the merge's user core (no write to DRAM and two reads back on the way to the table; no L1
        # tensor of its own: the user core reads the root core's output buffer). The
        # merge's cores then lie beside the scan's 8 x 8 grid: sender (0, 8), hub (1, 8), the users (2..9, 8), and
        # the cut runs on the users' cores (their second data-movement processor). The table it writes is the
        # three programs' in every bit (the same survivor, the same counts, the same cut word).
        self.sel_one = os.environ.get("HY4_SEL_ONE") == "1"
        self.merge = tm.TopkMergeHub(
            self.mesh,
            users=ROWS,
            bits=tuple(bits),
            survivors=self.scan.out,
            cuts=self.cut.cuts,
            **(
                {"sender_core": (0, 8), "hub_core": (1, 8), "one": [self.scan.core_of(u, 0) for u in range(ROWS)]}
                if self.sel_one
                else {}
            ),
            **({"windows": True} if self.topk_win else {}),
            # (the timing build: the hub's and the user cores' stamps: tests/test_step_map.py's SELECT line)
            **({"timing": True} if self.timing else {}),
        )
        af.set_keys(
            keys,
            0,
            self.full_layers,
            **({} if key_geometry is None else {"geometry": key_geometry}),
            **({} if key_tables is None else {"tables": key_tables}),
        )
        af.set_scan(self.scan)
        ttnn.synchronize_device(self.mesh)
        return af

    def set_positions(self, positions):
        """The 8 rows' positions of the pass (0xFFFFFFFF: an idle row), for the appends of both program sets (one
        tensor)."""
        self.a.set_positions(positions)

    def set_contexts(self, contexts):
        """The 8 rows' visible lengths for the scan (position + 1: a query sees the key of its own position; 0: an
        idle row). It rewrites the scan's step pages whole: before a step, never between a P1 and its scan."""
        self.scan.set_contexts(contexts)

    # ------------------------------------------------------------------------------------------ programs
    def _set_of(self, state):
        """The AttnLayer (program set) a layer's P1 and P2 are built with."""
        return state.a if state.a is not None else self.a

    def _use16(self, state):
        """rows16: the layer's 16-row sets as the current ones of the 16-row AttnLayer and MlpLayer."""
        a = self.a16
        assert (
            a is not None and state.attn16 is not None and (state.mlp16 or state.dense2) is not None
        ), f"layer {state.key} has no 16-row program set (a full-indexer layer)"
        for k in A.LayerSet.FIELDS:
            setattr(a, k, getattr(state.attn16, k))
        state.attn16.programs = {}
        a._programs = {}
        if state.mlp16 is not None:
            state.mlp16.use(state.mlp_state)
        else:
            state.mlp.use(state.mlp_state)
            state.dense2.use(state.dense2_state)
        self._current = state

    def layer_programs16(self, state, post=False, mlp_post=False):
        """rows16: [(name, io, MeshProgramDescriptor)] of the layer's 16-row P1, P2 and MLP program.
        post: P1's leading post-mix of the layer before's F; mlp_post: the MLP program's leading post-mix of the
        attention's F. Both are each site's post-mix on its own 8 rows of F: rows 0..7 in the first site's F tensor,
        rows 8..15 in the second site's range of the arena (P2's post units and the MLP's down cores write their
        output split by row block). With both set the three programs are a layer of a chain (step_programs16).
        No canary kernel in the 16-row programs yet."""
        a = self.a16
        self._use16(state)
        p1 = a.p1(post=post)
        p2 = a.p2()
        a._programs = {}
        out = [("p1", *p1), ("p2", *p2)]
        # (a dense layer: its 8-row program on the first site, then on the second: Stack._dense2)
        for name, m in (
            (("mlp", state.mlp16),) if state.mlp16 is not None else (("mlp", state.mlp), ("mlp2", state.dense2))
        ):
            io, desc = m.program(post=bool(mlp_post))
            out.append((name, [t for t in io if not isinstance(t, Alias)], desc))
        return out

    def step_programs16(self, first_post=True):
        """rows16: every program of a 16-row pass over the layers, in order: per layer P1 (with the leading post-mix
        from the second layer on, or on the first too: first_post, the embedding as F: EndsIn(rows=16)), P2, the MLP
        program with its leading post-mix. Every layer must have 16-row sets (a shared-indexer MoE layer today)."""
        out = []
        for n, state in enumerate(self.layers):
            for name, io, desc in self.layer_programs16(state, post=first_post or n > 0, mlp_post=True):
                out.append((f"{name}[{state.key}]", io, desc))
        return out

    def _use(self, state):
        a = self._set_of(state)
        for k in A.LayerSet.FIELDS:  # the layer's set as the AttnLayer's current one (AttnLayer.layer_set())
            setattr(a, k, getattr(state.attn, k))
        if getattr(self, "_sel", None) is not None:  # (the table's address is the descriptor's: no new program)
            a.sel = state.sel if state.sel is not None else self._sel
        # the per-layer hook (spec 3.4 R5): the selection form of P2 and the append's latent eps of THIS layer. A
        # layer without a hook leaves the set's form alone unless a hooked layer before it changed it (a caller's own
        # set_ranges around a build, the MTP layer's, stays), and has the set's eps: its descriptors are the ones it
        # had before the hook existed.
        if state.source is not None:
            a.set_source(*state.source)
        elif getattr(a, "source_pages", None) is not None:
            a.set_source(None, None)
        if state.latent_eps is not None:
            if not getattr(a, "_eps_hooked", False):  # (the set's own eps, given back to the next layer without one)
                a._eps_kept, a._eps_hooked = a.kv_norm_eps, True
            a.kv_norm_eps = state.latent_eps
        elif getattr(a, "_eps_hooked", False):
            a.kv_norm_eps, a._eps_hooked = a._eps_kept, False
        state.attn.programs = {}
        a._programs = {}
        state.mlp.use(state.mlp_state)
        self._current = state

    def layer_programs(self, state, post: bool, audit: bool = False, mlp_post: bool = True):
        """[(name, io tensors, MeshProgramDescriptor)] of the layer's P1, P2 and MLP program. post: P1's leading
        pass also does the post-mix of the F on the site cores (a layer before left it). mlp_post=False
        (measurement: next to a 16-row pass, which has no post-mix yet): the MLP program without its own."""
        a = self._set_of(state)
        self._use(state)
        m = state.mlp
        mlp_built = None
        # (a layer in front of a HEAD with a resident, unsplit site: LayerState.head_next, set by DecodeModel with
        # HY4_TAIL_HEADS=1: its MLP program's site leaves the next entry as fn^T)
        m.site_tail_off = bool(getattr(state, "head_next", False))
        if getattr(m, "site_resident", False):
            # (the MLP program first: P2's fetch of the MLP site's data needs the place the MLP program gives them)
            mlp_built = self._mlp_program(m, mlp_post)
        a._p2_chip = self._p2_chip
        try:
            p1 = a.p1(post=post)
            p2 = a.p2()
        finally:
            del a._p2_chip
        if audit:
            self.audits = getattr(self, "audits", [])
            for coord in self._audit_coords():
                self.audits.append((state.key, "p1", coord, a.feed_audit("p1", coord)))
                self.audits.append((state.key, "p2", coord, a.feed_audit("p2", coord)))
        a._programs = {}
        io, desc = mlp_built if mlp_built is not None else self._mlp_program(m, mlp_post)
        m.site_tail_off = False
        # (LayerState.snap, set by fused/dfly2 state.py DraftState.attach on the DFly2 drafter's paired layers: the
        # copy of the selection table this layer's cut left, behind the cut and before anything else writes it)
        snap = [("snap", *state.snap)] if state.full and getattr(state, "snap", None) is not None else []
        return (
            [("p1", *p1)]
            + (self.selection_programs(state) if state.full else [])
            + snap
            + [("p2", *p2), ("mlp", io, desc)]
        )

    def _mlp_program(self, m, mlp_post):
        """(io, MeshProgramDescriptor) of the layer's MLP program as this module assembles it (the canary on the heads;
        the timing build's stamp words of the resident site's relay)."""
        if getattr(m, "site_resident", False) and self.timing:
            # (the attention transport's stamp words of the root's reduce cores: nothing else writes them in the
            # MLP program)
            m.fetch_stamps = self.a.t.word_address(tp.W_STAMP)
        m._chip_program = lambda coord, post_: self._mlp_chip(m, coord, post_)
        try:
            io, desc = m.program(post=bool(mlp_post))
        finally:
            del m._chip_program
        return [t for t in io if not isinstance(t, Alias)], desc

    def selection_programs(self, state):
        """[(name, io, MeshProgramDescriptor)] of a full layer's scan, merge and cut, between its P1 and its P2. The
        scan's descriptor is the layer's (its slots in the key store are runtime arguments of the key reader); the
        merge's and the cut's are one each for all layers."""
        assert state.full and self.scan is not None
        scan, cut, merge = self.scan, self.cut, self.merge
        if getattr(self, "sel_one", False):
            mesh_desc = ttnn.MeshProgramDescriptor()
            for coord in scan.coords:
                desc = self._sel_one_chip(state, coord)
                mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = desc
            io = []
            for t in scan.io_tensors() + merge.io_tensors() + cut._io():
                if not any(t is u for u in io):
                    io.append(t)
            return [("sel", io, mesh_desc)]
        if "merge" not in self._sel_descs:
            self._sel_descs["merge"], self._sel_descs["cut"] = merge.descriptor(), cut.descriptor()
        slots = [u * self.full_layers + state.rank for u in range(ROWS)]
        return [
            ("scan", scan.io_tensors(), scan.descriptor(slots=slots, rank=state.rank)),
            ("merge", merge.io_tensors(), self._sel_descs["merge"]),
            ("cut", cut._io(), self._sel_descs["cut"]),
        ]

    def _sel_one_chip(self, state, coord):
        """HY4_SEL_ONE: the ONE program of a full layer's scan, merge and cut on chip ``coord``: the scan's kernels
        on its 64 cores (program semaphores 8, 9), the merge's hub, user and sender kernels on (0..9, 8), the cut on
        the user cores' other data-movement processor (program semaphores 0..7). Hand-overs inside the program:
        scan root core u -> user core u (the survivor's address, counted); user kernel -> cut kernel (counted)."""
        from models.experimental.hy4_preview.fused.collective import collective as cl
        from models.experimental.hy4_preview.fused.merges import topk_merge as tm

        scan, cut, hub = self.scan, self.cut, self.merge
        assert hub.one is not None and tm.CB_SURVIVOR == 0
        assert not set(hub.user_cores + [hub.hub_core, hub.sender_core]) & set(scan.cores)
        d = hub.device_index[tuple(coord)]
        state_addr = ttnn.get_device_tensors(hub.state)[d].buffer_address()
        slots = [u * self.full_layers + state.rank for u in range(ROWS)]
        desc = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
        scan.append_to(
            desc, coord, semaphore_base=8, slots=slots, rank=state.rank,
            handover=(hub.user_cores, state_addr + 4 * tm.W_SURV),
        )  # fmt: skip
        frag = cl.Fragment(self.mesh, coord, desc, hub.sender_core, [hub.hub_core], hub.wait_limit, timing=hub.timing)
        hub.append_to(desc, frag, coord)
        frag.finish()
        cut.append_to(desc, coord, hub.user_cores, state_addr, hub.wait_limit)
        return desc

    def _selection_chip(self, state, coord):
        """[(name, ProgramDescriptor)] of the scan's and the merge's program on one chip (cb_audit, l1_report). The
        cut's is built inside Cut.descriptor: 2 x 4,096 + 8,192 + 64 B of buffers on the users' root scan cores."""
        from models.experimental.hy4_preview.fused.collective import collective as cl

        if getattr(self, "sel_one", False):
            return [("sel", self._sel_one_chip(state, coord))]
        new = lambda: ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
        slots = [u * self.full_layers + state.rank for u in range(ROWS)]
        scan = self.scan.append_to(new(), coord, slots=slots, rank=state.rank)
        merge, hub = new(), self.merge
        frag = cl.Fragment(self.mesh, coord, merge, hub.sender_core, [hub.hub_core], hub.wait_limit, timing=hub.timing)
        hub.append_to(merge, frag, coord)
        frag.finish()
        return [("scan", scan), ("merge", merge)]

    # the two per-chip programs that carry a canary on the heads but the root
    def _canary_kernel(self, kind, mlp=None):
        a, mt = self.a, self.mt
        base = tp.address(self.canary)
        if kind == "p2":  # finished: this chip's sender has served its 4 X5 ops (P2's last read of the reused ranges)
            # (AttnLayer(link2 >= 3): the first sender has the first half of X5's parts as its first ops)
            first = a.t.split if getattr(a, "link2", 0) >= 3 else len(A.REDUCE)
            done = [a.noc_word(A.SENDER), a.aword(A.W_SERVED), (1 << first) - 1]
            counters = [
                (a.noc_word(c), mt.word_address(tp.W_S1)) for c in self.mlp_reduce
            ]  # the MLP's stage-1 arrivals
            words, scratch, processor, noc = base, base + 128, ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0
        else:  # finished: the reduce cores have staged the row sum (the MLP's last read of its stage-1 landing)
            # (MlpLayer.link2: the first sender has the first half of the parts; the second half's bits are on the
            # second sender core)
            first = mt.split if getattr(mlp, "link2", False) else len(self.mlp_reduce)
            done = [a.noc_word(M.SENDER), mt.word_address(tp.W_READY), sum(Sender.bit(k) for k in range(first))]
            overlap = [c for c in A.MERGE if c in self.mlp_reduce]  # landing cores of the next P1's X3
            # (with early queries X3's arrivals are counted per source chip in words 0..3 of the landing core)
            arrival = list(range(4)) if a.early_q else [A.W_QARR]
            counters = [(a.noc_word(c), a.aword(w)) for c in overlap for w in arrival]
            words, scratch, processor, noc = base + 64, base + 192, ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1
        assert scratch % 16 == 0
        rt = ttnn.RuntimeArgs()
        x, y = CANARY_CORE
        rt[x][y] = done + [self.canary_limit, words, scratch, len(counters)] + [v for pair in counters for v in pair]
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "canary.cpp"),
            core_ranges=tp.core_set([CANARY_CORE]),
            compile_time_args=[],
            runtime_args=rt,
            defines=[],
            config=ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc),
        )

    def sanity_program(self):
        """sanity_program on this Stack's canary words: (io, descriptor)."""
        assert self.canary is not None
        return sanity_program(self.mesh, self.canary)

    def sanity_counts(self):
        return sanity_counts(self.canary)

    def _has_canary(self, coord) -> bool:
        coord = tuple(coord)
        return self.canary is not None and self.mt is not None and self.topo.is_head(coord) and coord != self.topo.root

    def _p2_chip(self, coord, stage="all"):
        a = self._set_of(self._current)  # (the layer's program set: _use)
        desc, io = type(a)._p2_chip(a, coord, stage)
        if stage == "all" and self._has_canary(coord):
            desc.kernels = list(desc.kernels) + [self._canary_kernel("p2")]
            io = io + [self.canary]
        m = self._current.mlp
        if stage == "all" and tuple(coord) == self.topo.root and getattr(m, "site_resident", False):
            io = io + self._site_fetch_in_p2(desc, m)
        return desc, io

    def _site_fetch_in_p2(self, desc, m):
        """MlpLayer(site_resident=True): the fetch of the layer's MLP site data rides in the root's P2 (fused/layer_mlp
        site_fetch.py). On the root's site cores P2 leaves the first data-movement processor idle on one column (its
        reduce cores and four cores without a role); each of those fetches its own data and relays those of the merge
        core of its grid row. The data go where the MLP program built for this layer has its site's buffers
        (``m.site_offset``: the MLP program is built before P2, layer_programs). Returns the io tensors to add."""
        if m.site_offset is None:  # (a caller that builds P2 alone: the audits)
            self._mlp_chip(m, self.topo.root, True)
        site = [(c.x, c.y) for c in self.site.cores]
        taken = set()
        for kernel in desc.kernels:
            cfg = kernel.config
            if isinstance(cfg, ttnn.WriterConfigDescriptor) or (
                isinstance(cfg, ttnn.DataMovementConfigDescriptor)
                and cfg.processor == ttnn.DataMovementProcessor.RISCV_0
            ):
                taken |= {(c.x, c.y) for c in ttnn.corerange_to_cores(kernel.core_ranges)}
        free = [c for c in site if c not in taken]
        busy = [c for c in site if c in taken]
        assert free, "P2 leaves no site core's first processor idle"
        fetchers = {c: [c] for c in free}
        for c in busy:  # (the idle core of the same grid row, else the one with the fewest)
            same = [f for f in free if f[1] == c[1]]
            fetchers[min(same or free, key=lambda f: len(fetchers[f]))].append(c)
        stamps = self.mt.word_address(tp.W_STAMP) if self.timing else None
        return m._fetch().append_riding(
            desc, self._current.site_mlp, m.site_offset, fetchers, hold_us=self.site_fetch_hold_us, stamps=stamps
        )

    def _mlp_chip(self, m, coord, post):
        desc, io = type(m)._chip_program(m, coord, post)
        if self._has_canary(coord):
            desc.kernels = list(desc.kernels) + [self._canary_kernel("mlp", m)]
            io = [self.canary] + io
        return desc, io

    def read_canary(self) -> dict:
        """{head coord: {"p2": [checks, found, seen, timeouts, polls of the last check, runs], "mlp": the same}}."""
        if self.canary is None:
            return {}
        ttnn.synchronize_device(self.mesh)
        tensors = ttnn.get_device_tensors(self.canary)
        out = {}
        for coord in self.topo.chips:
            if self._has_canary(coord):
                words = (ttnn.to_torch(tensors[self.topo.chip(coord)]).to(torch.int64) & 0xFFFFFFFF).reshape(-1, 16)
                out[coord] = {"p2": [int(v) for v in words[0][:6]], "mlp": [int(v) for v in words[1][:6]]}
        return out

    def canary_summary(self) -> dict:
        """Totals over the heads: checks, checks that found an arrival, polls that ran out, runs, per program."""
        out = {}
        for kind in ("p2", "mlp"):
            rows = [v[kind] for v in self.read_canary().values()]
            out[kind] = {
                "checks": sum(r[C_CHECKS] for r in rows),
                "found": sum(r[C_FOUND] for r in rows),
                "timeouts": sum(r[C_TIMEOUTS] for r in rows),
                "runs": sum(r[C_RUNS] for r in rows),
                "max_polls": max([r[C_POLLS] for r in rows], default=0),
            }
        return out

    def check_parsed(self, name, coords=None) -> list:
        """After a parse-only run of program ``name`` ("p1", "p2", "mlp"): the chips whose sender page differs from
        the table the host built, as [(coord, [(index, read, wanted), ...])]."""
        a, wrong = self.a, []
        ttnn.synchronize_device(self.mesh)
        for c in coords or self.topo.chips:
            if name == "mlp":
                want = self.mt.parsed[c]
                page = (
                    ttnn.to_torch(ttnn.get_device_tensors(self.mparse)[self.topo.chip(c)]).to(torch.int64) & 0xFFFFFFFF
                )
                page = [int(v) for v in page.flatten()[: len(want)]]
            else:
                want = a.parsed.get((name, c))
                if want is None:
                    continue
                page = a.read_parsed(c, len(want))
            if page != want:
                wrong.append((c, [(i, hex(x), hex(y)) for i, (x, y) in enumerate(zip(page, want)) if x != y][:8]))
        return wrong

    def reset(self):
        """After a run that left a status (a parse-only run does): every hand-over word of both halves to zero."""
        a = self.a
        for s in (self.a, self.af):  # (the go words are one set for all layers of a program set)
            for state in [st for st in self.layers if self._set_of(st) is s][:1]:
                s.pre, s.query, s.post = state.attn.pre, state.attn.query, state.attn.post
                s.reset()
        for m in self.mlps.values():
            m.reset()
        if a.sm is not None:
            a.sm.reset_semaphores()
        if self.merge is not None:
            self.merge.reset()
        ttnn.synchronize_device(self.mesh)

    def arena_rest(self) -> list:
        """[(core, offset, bytes)] of the arena a restore must zero: the three projection groups' status words (zero
        at rest) and what the attention's program sets keep from one launch to the next (AttnLayer.rest_ranges: the
        counter cells of Xa as one op, the streaming pre hub's arm cell, whose zero is "not armed")."""
        from models.experimental.hy4_preview.fused.projections import program as PJ

        lay = self.a.lay
        ranges = [
            (hub, off, 4 * PJ.STATUS_WORDS)
            for hub, off in ((A.PRE_HUB, lay.pre_status), (A.QUERY_HUB, lay.q_status), (A.POST_HUB, lay.post_status))
        ]
        for one in (self.a, self.a16, self.af):
            for core, off, n in [] if one is None else one.rest_ranges():
                if (tuple(core), int(off), int(n)) not in ranges:
                    ranges.append((tuple(core), int(off), int(n)))
        return ranges

    def declare_arena(self):
        """The arena's declaration in the host-write registry (hostwrites.scratch): scratch but arena_rest(). What
        the restore after a prefill pass zeroes is THIS list (restore.py; the stack's replay writes over the whole
        arena on every core: PLAN.md section 26), so a word of the arena that a kernel reads before the step wrote it
        and that is not in it holds the stack's bytes in the first decode pass after a prefill pass. Called again
        when a program set is added (set_indexer); before any restore is made."""
        a = self.a
        assert not getattr(self, "restores", []), "the arena's ranges at rest changed after a restore was made"
        if a.arena.is_allocated() and not self.hw.unregistered({"arena": a.arena}):
            self.hw.scratch(a.arena, self.arena_rest(), "fused/model/PLAN.md section 26; AttnLayer.rest_ranges")

    def make_restore(self, chips=None, hooks=()):
        """The restore of the step's L1 as a program (restore.py Restore), remembered by the Stack: a host write this
        Stack makes into a stored tensor afterwards (set_frame_tables) refreshes its image in the same call."""
        from models.experimental.hy4_preview.fused.model.restore import Restore

        # (every range a program set needs zeroed is in the plan: a set that was added without declare_arena would
        # compute on the prefill stack's bytes after a pass, with every status empty)
        entry = self.hw.live().get(hostwrites._address(self.a.arena)) if self.a.arena.is_allocated() else None
        if entry is not None and entry.scratch is not None:
            missing = [r for r in self.arena_rest() if r not in entry.scratch[0]]
            assert not missing, f"arena ranges a restore must zero are not in its plan: {missing}"
        self.restores = getattr(self, "restores", [])
        self.restores.append(Restore(self.mesh, self.hw, chips=chips, hooks=hooks))
        return self.restores[-1]

    def set_frame_tables(self, table):
        """The frame tables of the 8 decode rows (fused/kv_store KvStore.table of the latent pool's geometry: one flat
        sequence of 8 x 128 frame bases) into BOTH of the attention's table tensors (sparse_mla's row readers', the
        append's), and the image of every restore program of this Stack refreshed: after this call the registry and
        the restore programs hold the new tables as the contents at rest. The one way a binding reaches the step."""
        a = self.a
        table = list(table)
        assert a.sm is not None and a.sm.frame_tables is not None, "set_cache with AttnLayer(reader_frames=True) first"
        a.sm.frame_tables.write(table)
        if a.frames is not None:
            a.frames.write(table)
        ttnn.synchronize_device(self.mesh)
        for r in getattr(self, "restores", []):
            r.refresh()

    def restore(self):
        """After a program that is not the step's wrote over the step's L1 (a prefill pass by trace replay): every L1
        tensor the host ever wrote gets its last host-written contents again, the global semaphores their initial
        values. Returns (tensors written, bytes per chip). The per-step inputs (hw.mark_per_step) are the caller's."""
        return self.hw.restore(self.mesh)

    def _audit_coords(self):
        chips = self.topo.chips
        picks = [self.topo.root] + [c for c in chips if self.topo.is_head(c) and c != self.topo.root][:1]
        return picks + [c for c in chips if not self.topo.is_head(c)][:1]

    def cb_audit(self, state, post: bool):
        """layer_attn's cb_audit (one producer and one consumer processor per circular buffer) on the per-chip
        programs of the layer as this module assembles them: root, a head, another chip. Returns the table rows."""
        a = self._set_of(state)
        self._use(state)
        rows = []
        for coord in self._audit_coords():
            # (the scan's and the merge's kernels are their pieces' own, unmodified, each a program of its own: the
            # table has no rows for them (layer_attn _cb_roles); the "declared twice" check below covers them)
            for name, desc in [
                ("p1", a._p1_chip(coord, post)[0]),
                ("p2", self._p2_chip(coord, "all")[0]),
                ("mlp", self._mlp_chip(state.mlp, coord, True)[0]),
            ] + (self._selection_chip(state, coord) if state.full else []):
                rows += [(state.key, name, coord) + row for row in A.cb_audit(desc)]
                # no buffer id is declared twice on a core inside one program
                seen = {}
                for cb in desc.cbs:
                    for fmt in cb.format_descriptors:
                        for core in ttnn.corerange_to_cores(cb.core_ranges):
                            k = (core.x, core.y, fmt.buffer_index)
                            assert (
                                k not in seen
                            ), f"{name} {coord}: circular buffer {fmt.buffer_index} twice on core {(core.x, core.y)}"
                            seen[k] = True
        a._programs = {}
        return rows

    def post_program(self):
        """The post-mix of the last MLP output, alone on the root: (io, MeshProgramDescriptor)."""
        return self.layers[-1].mlp.post_program()

    def step_programs(self, first_post=False, last_post=True, audit=False):
        """Every program of a step over all layers, in order."""
        out = []
        for n, state in enumerate(self.layers):
            for name, io, desc in self.layer_programs(state, post=first_post or n > 0, audit=audit):
                out.append((f"{name}[{state.key}]", io, desc))
        if last_post:
            out.append(("post", *self.post_program()))
        return out

    @staticmethod
    def launch(programs):
        for _, io, desc in programs:
            (ttnn.experimental.prepare_generic_op if is_mock() else ttnn.generic_op)(io, desc)

    # ------------------------------------------------------------------------------------------ host side
    def set_streams(self, x):
        """[8, 4, 6144], or (rows16) [16, 4, 6144] for a 16-row pass: the root's site rows (the first site's are one
        tensor for both sets)."""
        (self.a if x.shape[0] == ROWS else self.a16).set_streams(x)

    def set_rope(self, cos, sin):
        """The pass's rows' cos / sin (8 rows: the 8-row set's tiles; rows16 with 16 rows: the 16-row set's)."""
        (self.a if cos.shape[0] == ROWS else self.a16).set_rope(cos, sin)

    def read_streams(self):
        return self.a.read_streams()

    def read_root(self):
        return self.a.read_root()

    def read_mlp_chip(self, state, coord, image=None, rows=ROWS):
        """A chip's MoE hub buffers after the layer's MLP program: x as it arrived [8, 6144], the chip's partial
        output [8, 6144], and on a MoE layer the router's scores [8, 256], picks [8, 8] and weights [8, 8].
        rows=16 (rows16): after the layer's 16-row MLP program ([16, ..])."""
        m = state.mlp if rows == ROWS else state.mlp16
        a, op = self.a, m.op
        chip = self.topo.chip(coord)
        image = a.read_arena(coord) if image is None else image
        payload = 2 * rows * HIDDEN
        raw = lambda off: A.bytes_bf16(a.arena_bytes(image, self.hub, off, payload), (payload // 512, 256))
        dev = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[chip])
        if rows != ROWS:  # ([16, 32] row tiles; the output as the MoE piece laid it out: out_split)
            out = {
                "x": ML.from_row_tiles(raw(self.hub_x).reshape(ML.K_TILES, -1), rows),
                "out": op.out_rows(raw(self.hub_out)),
            }
        elif self.alias_hub:
            out = {"x": ML.from_row_tiles(raw(self.hub_x)), "out": ML.from_row_tiles(raw(self.hub_out))}
        else:
            out = {"x": ML.from_row_tiles(dev(op.x).float()), "out": ML.from_row_tiles(dev(op.out).float())}
        if m.dense:
            return out
        # (a set that shares the other's hub tensors: its rows and tiles are their first bytes)
        picks = (dev(op.picks).to(torch.int32) & 0xFFFF)[:rows]
        scores = dev(op.scores).float().flatten()[: op.router_cols * 32 * rows].reshape(op.router_cols, 32 * rows)
        return {
            **out,
            "scores": ML.from_row_tiles(scores, rows),
            "ids": picks[:, :8],
            "weights": picks[:, 8:].contiguous().to(torch.int16).view(torch.bfloat16).float(),
        }

    def status(self) -> dict:
        """Everything that is not at rest in either half after a step. Empty when the step completed."""
        out = {("attn",) + tuple(k if isinstance(k, tuple) else (k,)): v for k, v in self.a.status().items()}
        if self.af is not None:  # (the full set's own: its transport's words; this piece's words are the first set's)
            for k, v in self.af.t.status().items():
                out[("attn_full",) + tuple(k if isinstance(k, tuple) else (k,))] = v
        for dense, m in self.mlps.items():
            for k, v in m.status().items():
                out[("mlp", "dense" if dense else "moe") + tuple(k if isinstance(k, tuple) else (k,))] = v
        if self.a16 is not None:  # (rows16: the 16-row sets' own words; the arena's and the site's are shared)
            for k, v in self.a16.status().items():
                out[("attn16",) + tuple(k if isinstance(k, tuple) else (k,))] = v
            if self.mlp16 is not None:
                for k, v in self.mlp16.status().items():
                    out[("mlp16",) + tuple(k if isinstance(k, tuple) else (k,))] = v
        return out

    def l1_bytes(self) -> int:
        return ttnn.get_memory_view(self.mesh, ttnn.BufferType.L1).total_bytes_allocated_per_bank

    def l1_report(self, programs_of=None) -> dict:
        """Persistent L1 tensors per core, and per kind of chip the largest set of program-allocated circular
        buffers of each of the layer's programs (tensor-backed ones take nothing more)."""
        view = ttnn.get_memory_view(self.mesh, ttnn.BufferType.L1)
        out = {
            "tensors": view.total_bytes_allocated_per_bank,
            "core": view.total_bytes_per_bank,
            "largest_free": getattr(view, "largest_contiguous_bytes_free_per_bank", None),
        }
        if programs_of is None:
            return out
        a = self._set_of(programs_of)
        self._use(programs_of)
        for coord in self._audit_coords():
            for name, desc in [
                ("p1", a._p1_chip(coord, True)[0]),
                ("p2", self._p2_chip(coord, "all")[0]),
                ("mlp", self._mlp_chip(programs_of.mlp, coord, True)[0]),
            ] + (self._selection_chip(programs_of, coord) if programs_of.full else []):
                per_core = {}
                for cb in desc.cbs:
                    backed = cb.has_buffer() if callable(cb.has_buffer) else cb.has_buffer
                    if backed:
                        continue
                    for c in ttnn.corerange_to_cores(cb.core_ranges):
                        per_core[(c.x, c.y)] = per_core.get((c.x, c.y), 0) + cb.total_size
                worst = max(per_core, key=per_core.get)
                out[(name, coord)] = (per_core[worst], worst, len(desc.kernels), len(desc.cbs))
        a._programs = {}
        return out
