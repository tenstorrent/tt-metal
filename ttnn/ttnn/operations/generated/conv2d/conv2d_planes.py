# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regime PLANES (split PLANES+WMC+FUSED2): a host input uploaded as tap planes, every window tile unpacked in place.

For a window on whole channel tiles at dilation 1 over ONE image that comes FROM THE HOST in row-major layout
(bfloat16), bfloat16 weights, with the output interleaved in DRAM:

  planes   The host writes the input before the program runs, into DRAM and into L1 alike, and the op chooses how a
           host input is laid out in L1 (Geometry.host_upload). So no cluster copies anything: for row class
           r = a mod s_h of the window's rows (r < min(kH, s_h)) and window column b, plane (r, b) is
               X[i', j] = in[i' s_h - pt + r, j s_w - pl + b]   (zero outside the image),  i' < H_out + Q_r, j < W_out,
           Q_r = (kH - 1 - r) // s_h: min(kH, s_h) x kW planes (3 for a 3x3 at stride 1, 6 at stride 2), each decimated
           by the strides. Tap (a, b) of output position p = i W_out + j is stick p + (a // s_h) W_out of plane
           (a mod s_h, b): the 32 positions of an output tile-row are 32 CONSECUTIVE sticks of the plane (row-major over
           H_out x W_out, crossing image-row ends freely). No padded output grid, no junk positions, no compaction.
  grid     g_m M groups x g_n N groups, each N group on grid rows of its own (the op's compact placement: one rectangle
           a group, so a share of the wave is ONE multicast and the groups' streams run side by side). Cluster (m, n)
           takes M group m's Q row-pairs (two output tile-rows each: G = 64 Q positions) and N group n's N_b channel
           tiles, the whole K.
  input    uploaded ONCE, height-sharded in L1, shard n g_m + m on cluster (m, n): for every plane the sticks
           [m G, m G + G + Q_r W_out) (zeros past the plane's end), the planes back to back in (r, b) order. The g_n
           clusters of an M group hold the same sticks, and neighbouring M groups share their halo rows: host bytes
           only. cb_band is borrowed from that shard (its head, where the shard is longer than a ring: the unpacker's
           source offset spans 2^20 face rows from the ring's base), pushed once by the writer hart.
  weight   N group n's slice W[all K, N_b channel tiles] (K_t x N_b tiles, one ALL ring, K-major) multicast down its g_m
           members by the op's wave (conv2d_weight_reader.cpp: the streamed head-first wave, CONV2D_WMC_HEAD, or the
           PIPE wave, CONV2D_WMC_PIPE; PlanesPlan.wave). The prepared weight is the op's K-major tap-major tensor
           (a prepared pair passed back to the op is taken as it is).
  NEOs     M-dealt: NEO t takes the cluster's row-pairs q = u C + t (U a NEO). A unit is the op's one-entry fused
           two-tile-row unit: two tile-rows x N_b channel tiles x the whole K in N_b / N_sub passes of 2 x N_sub
           accumulators, every window tile UNPACR_TILIZE straight from the plane shard (row pitch one stick), the snake
           with walks A and B in turn, unit 0's first pass k-outer as the wave's shares land.
  output   interleaved in DRAM, tile layout: a pass's 2 x N_sub tiles are one block of cb_out_tiles, stored page by
           page by the writer hart. A row-pair slot past the call's last row-pair is neither computed nor stored; a
           tile-row past the output's last (an odd number of tile-rows) is computed on zero sticks and not stored.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import ttnn

from . import conv2d_program_artifacts as art
from .conv2d_neon import W_FUSED_PASS, op_rank
from .conv2d_padgrid import (
    HEAD_MAX_SHARES,
    HEAD_WAVE_ARGS,
    WMC_HEAD_SEMAPHORES,
    head_bias_rows,
    head_wave_args,
    snake_weight,
)

E = ttnn.experimental
TILE = art.TILE
KERNEL_DIR = Path(__file__).parent / "kernels"

# --- the split's knobs (one source each) ---
PLANES = True  # the rule may take the split
PLANES_UNIT_TILE_ROWS = 2  # the fused unit's tile-rows (the snake needs two)
PLANES_WRITERS = 1  # one hart hands the plane shard to the NEOs and stores the output
# The wave of a PLANES plan (the op's PIPE wave, its knobs taken per N group). PLANES_DRAM_READERS: an N group's
# injectors reading DRAM at once. PLANES_SHARE_TILES: a share of an N group's slice, in tiles (at most one share a
# member).
PLANES_DRAM_READERS = 2
PLANES_SHARE_TILES = 24
PLANES_HEAD_SHARE_TILES = 20
# PLANES_WAVE: the wave of a PLANES plan, both the op's (conv2d_weight_reader.cpp). "head": the streamed head-first wave
# (CONV2D_WMC_HEAD: the group's bias by its bias injector, a first share of half a share, a landing word a share, no
# token), shares of PLANES_HEAD_SHARE_TILES tiles (at most one a member and HEAD_MAX_SHARES), the NEOs waiting K
# tile-row by K tile-row; where a group has no member whose hart is free at the head (PlanesPlan.wave) the PIPE
# wave ("pipe", CONV2D_WMC_PIPE) in shares of PLANES_SHARE_TILES tiles. The head-first wave is the faster of the two
# where it applies. With either wave, two injectors of a group reading DRAM at once (PLANES_DRAM_READERS) deliver the
# slice sooner than one or three.
PLANES_WAVE = "head"
# PLANES_HEAD_RAMP: where a unit has ONE channel tile (n_b = 1) the wave's first shares ramp up to a whole one, in
# sixths of a whole share: half, two thirds, five sixths, then whole shares (PlanesPlan._rows). There the NEOs take a K
# tile-row, one weight tile, more slowly than the multicast stream delivers one, so after its head the wave stays ahead
# of the products and only the head holds the NEOs: the other injector of the first turn on DRAM has to read its share
# before it can send it, and a whole second share behind a first of half a share would hold every NEO for it. With two
# channel tiles a unit the NEOs take a weight tile sooner, the stream keeps pace with the products only in whole
# shares, and the first share alone is half a share.
PLANES_HEAD_RAMP = (3, 4, 5)

SPLIT = "PLANES+WMC+FUSED2"


def plane_classes(geo) -> list:
    """The planes' row classes, [(r, Q_r)] in the shard's order: r = a mod s_h over the window's rows a (dilation 1),
    Q_r = (kH - 1 - r) // s_h the plane rows a tap of class r reaches past an output row. kW planes a class."""
    return [(r, (geo.kh - 1 - r) // geo.sh) for r in range(min(geo.kh, geo.sh))]


def planes_reason(geo) -> str | None:
    """Why PLANES cannot take the call (None: it can). `geo` is the call's geometry with its input where the op puts a
    host input in L1 (the plan re-shards it as planes)."""
    if (geo.dh, geo.dw) != (1, 1):
        return "PLANES: dilation 1 (the planes' row classes are the window's rows mod the stride)"
    if geo.c_in % TILE:
        return "PLANES: input channels a multiple of 32 (the planes' row pitch is the stick, whole tiles)"
    if geo.tiled or geo.host_upload != art.HOST_L1_SHARDS:
        return "PLANES: a row-major input from the host (the op uploads it as tap planes)"
    if geo.elem_bytes != 2 or geo.in_pitch != geo.stick_bytes:
        return "PLANES: a bfloat16 input (its sticks back to back in the shard)"
    if geo.n != 1 and any(q for _, q in plane_classes(geo)):
        # a plane of several images has Q_r rows between two images: a tile-row's positions of the next image are not
        # the sticks behind the last image's (not built: image-wise offsets)
        return "PLANES: one image (or a window no taller than its stride)"
    return None


def planes_call_reason(weight_dtype, out_dram: bool) -> str | None:
    """Why PLANES cannot take the call for what is not its geometry (None: it can): the prepared weight in bfloat16
    (the fused unpack's SrcA format, as built and tested), and an output that is left interleaved in DRAM, as that of
    a convolution run through DRAM is (the writer stores whole tiles there)."""
    if weight_dtype != ttnn.bfloat16:
        return "PLANES: bfloat16 weights"
    if not out_dram:
        return "PLANES: an output interleaved in DRAM (a convolution through DRAM)"
    return None


@dataclass(frozen=True)
class PlanesPlan(art.Plan):
    """A PLANES plan. `geo` is the call's geometry, its input shard the cluster's plane shard (in_shard_rows sticks).
    `rounds_per_group` counts ROW-PAIRS a cluster (Q = U C); the wave sees the N groups as the op's (cores as
    art.plan_cores places them: each group on grid rows of its own)."""

    # --- the dealing ---
    @property
    def num_rounds(self) -> int:  # the call's row-pairs
        return -(-self.geo.m_t // self.m_b)

    @property
    def mb2(self) -> bool:
        return True

    @property
    def units_per_neo(self) -> int:  # U: row-pairs a NEO
        return self.rounds_per_group // self.C

    @property
    def passes(self) -> int:  # fills of DEST a row-pair
        return self.n_b // self.n_sub

    @property
    def blk(self) -> int:  # a pass's tiles: 2 x N_sub
        return self.m_b * self.n_sub

    def group_rounds(self, m: int):
        """(first row-pair, real row-pairs) of M group m."""
        first = m * self.rounds_per_group
        return first, max(0, min(self.rounds_per_group, self.num_rounds - first))

    # --- the planes ---
    @property
    def group_sticks(self) -> int:  # G: output positions a cluster
        return self.rounds_per_group * self.m_b * TILE

    @property
    def plane_count(self) -> int:
        return len(plane_classes(self.geo)) * self.geo.kw

    @property
    def shard_sticks(self) -> int:  # every plane's sticks of a cluster: G + Q_r W_out each
        return sum(self.geo.kw * (self.group_sticks + q * self.geo.w_out) for _, q in plane_classes(self.geo))

    @property
    def shard_bytes(self) -> int:
        return self.shard_sticks * self.geo.in_pitch

    @property
    def band_entries(self) -> int:  # cb_band: the shard, or its head where it is longer than a ring
        return min(self.shard_bytes, art.RING_CAP) // self.geo.tile_bytes

    def band_of(self, m: int):  # nothing staged
        return 0, 0

    @property
    def band_sticks(self) -> int:
        return 0

    @property
    def band_bytes(self) -> int:
        return 0

    @property
    def band_staged_bytes(self) -> int:
        return 0

    @property
    def window_depth_blocks(self) -> int:  # no window ring
        return 0

    # --- the wave ---
    @property
    def wave(self) -> str:
        """The plan's wave: "head" (PLANES_WAVE: the streamed head-first wave) where a group has a member whose hart is
        free at the head for its bias (fewer shares than members, or more shares than read at a time:
        conv2d_padgrid's gate), else "pipe" (the PIPE wave)."""
        wave = PLANES_WAVE
        if wave == "head":
            shares = len(self._rows(min(self.g_m, HEAD_MAX_SHARES), PLANES_HEAD_SHARE_TILES))
            if not (shares < self.g_m or shares > self.wmc_dram_readers):
                return "pipe"
        return wave

    def _rows(self, most: int, share_tiles: int) -> list:
        """A K-ordered cut of the slice in K tile-rows (they sum to K_t): about `share_tiles` tiles a piece, at most
        `most` pieces, the first of half a piece where that leaves it a K tile-row; with one channel tile a unit the
        first pieces ramp up to a whole one (PLANES_HEAD_RAMP)."""
        k_t = self.geo.k_t
        count = -(-(k_t * self.n_b + share_tiles // 2) // share_tiles)
        count = max(1, min(count, most, k_t))
        if count == 1:
            return [k_t]
        if self.n_b == 1 and count > len(PLANES_HEAD_RAMP):  # one channel tile a unit: the first shares ramp up
            weights = list(PLANES_HEAD_RAMP) + [6] * (count - len(PLANES_HEAD_RAMP))
            ends = [round(k_t * sum(weights[: j + 1]) / sum(weights)) for j in range(count)]
            ramp = [end - begin for begin, end in zip([0] + ends, ends)]
            if min(ramp) >= 1:
                return ramp
        per = min(k_t - (count - 1), -(-2 * k_t // (2 * count - 1)))  # K tile-rows a whole piece
        while k_t - (count - 1) * per < 1:
            per -= 1
        return [k_t - (count - 1) * per] + [per] * (count - 1)

    @property
    def head_rows(self) -> list:
        """The head-first wave's shares (at most one a member), in K tile-rows."""
        return self._rows(min(self.g_m, HEAD_MAX_SHARES), PLANES_HEAD_SHARE_TILES)

    @property
    def wmc_shares(self) -> int:
        if not self.wmc:
            return 0
        if self.wave != "pipe":
            return len(self.head_rows)
        return max(1, min(self.g_m, -(-self.geo.k_t * self.n_b // PLANES_SHARE_TILES)))

    @property
    def wmc_dram_readers(self) -> int:
        return PLANES_DRAM_READERS

    @property
    def wmc_pipe(self) -> bool:  # nothing else lands at a cluster: the reads go under the multicasts
        return self.wmc

    @property
    def wmc_bias_inject(self) -> bool:  # the head-first wave's bias injector, else the op's rule
        return self.geo.has_bias if self.wave != "pipe" else super().wmc_bias_inject

    # --- rings ---
    @property
    def out_entries(self) -> int:  # every block of the cluster: no slot is reused
        return self.rounds_per_group * self.m_b * self.n_b

    @property
    def out_in_place(self) -> bool:
        return False

    @property
    def out_shadow(self) -> bool:
        return False

    def ring_bytes(self) -> int:
        """The rings of the op's own (the plane shard is the uploaded tensor's, counted in footprint_bytes)."""
        g = self.geo
        return g.tile_bytes * (
            self.weight_entries + self.weight_hi_entries + (self.bias_entries if g.has_bias else 0) + self.out_entries
        )

    def footprint_bytes(self) -> int:
        return self.ring_bytes() + self.shard_bytes

    # --- the rule's terms ---
    def limit_terms(self) -> dict:
        """The op's terms as a PLANES plan incurs them (relative tile weights): the busiest NEO's snake products;
        nothing gathered or staged (the windows are the cluster's plane shard); the cluster's slice; the part's DRAM
        (the weight once)."""
        g = self.geo
        engine = self.units_per_neo * self.m_b * g.k_t * self.n_b * snake_weight(self.n_sub)
        weight = g.k_t * self.n_b * art.W_DRAM_CLUSTER
        part = g.k_t * g.n_t * art.W_DRAM_PART
        return {"engine": engine, "gather": 0.0, "weight": weight, "stage": 0.0, "part": part}

    def land(self) -> float:
        """What a cluster's NoC interface lands (W_COPY a tile): its slice and the bias."""
        g = self.geo
        return (g.k_t * self.n_b + (self.n_b if g.has_bias else 0)) * art.W_COPY

    def chain(self) -> float:
        """The busiest NEO's chain: its products and its passes' fixed work."""
        return self.limit_terms()["engine"] + self.units_per_neo * self.passes * W_FUSED_PASS

    def deliver(self) -> float:
        """The wave's delivery of the slice over the grid rows an N group spans (W_MCAST_ROW a tile and row)."""
        return self.geo.k_t * self.n_b * -(-self.g_m // self.grid_x) * art.W_MCAST_ROW if self.grid_x else 0.0

    def store(self) -> float:
        """The output tiles of the NEOs' last passes, written to DRAM after the last pack (the part's DRAM a page)."""
        return self.last_tiles * art.W_DRAM_PART

    def rank(self) -> tuple:
        """The rule's reading of a PLANES plan (planes_choice): its first units follow the wave, so the call takes the
        longest of the NEO's chain, the slice's landing and its delivery over the group's rows, never under the part's
        DRAM; then the last passes' output tiles are written (one N group over several grid rows whose NEOs each run
        a single pass, for example, pays both the delivery over those rows and all its output at the end)."""
        return (max(self.chain(), self.land(), self.deliver(), self.limit_terms()["part"]) + self.store(), self.chain())

    @property
    def last_tiles(self) -> int:
        """The output tiles of the NEOs' last passes (written to DRAM after the last pack: PlanesPlan.store)."""
        return -(-self.geo.m_t * self.geo.n_t // (self.units_per_neo * self.passes))

    def knobs(self) -> dict:
        base = super().knobs()
        base.update(
            {
                "units_per_neo": self.units_per_neo,
                "passes_per_unit": self.passes,
                "plane_count": self.plane_count,
                "plane_shard_sticks": self.shard_sticks,
                "band_entries": self.band_entries,
                "out_entries": self.out_entries,
                "WINDOW_DEPTH_BLOCKS": 0,
                "window_block_entries": 0,
                "band_chunked": False,
                "PLANES_SHARE_TILES": PLANES_SHARE_TILES,
                "PLANES_HEAD_SHARE_TILES": PLANES_HEAD_SHARE_TILES,
                "PLANES_DRAM_READERS": PLANES_DRAM_READERS,
                # the head-first wave's shares in K tile-rows (ramped where n_b = 1)
                "PLANES_HEAD_RAMP": list(PLANES_HEAD_RAMP),
                "head_share_rows": self.head_rows if self.wave == "head" else [],
                # the bias injector reads the bias's rows alone where the bias would hold share 0 back
                "head_bias_rows": bool(
                    self.wave == "head" and self.geo.has_bias and head_bias_rows(self, self.head_rows)
                ),
                "wave": self.wave,
                "wmc_dram_readers": self.wmc_dram_readers,
                "last_pass_tiles": self.last_tiles,
                "thread_plan": [0, self.C, PLANES_WRITERS, self.threads.weight_readers],
                "host_upload": "l1_planes",
                "host_shard_rows": self.shard_sticks,
            }
        )
        return base


def plane_geometry(geo, shard_sticks: int):
    """`geo` with the plane shard of a plan as its input shard."""
    return replace(geo, in_shard_rows=shard_sticks, in_shard_bytes=shard_sticks * geo.in_pitch, in_shards_by_plan=True)


def choose_planes_plan(geo, grid_x: int, grid_y: int, budget: int, threads=art.THREAD_PLAN) -> PlanesPlan:
    """The best PLANES plan of the call by (PlanesPlan.rank, clusters), or NotImplementedError naming what failed.
    Plans enumerated: every g_n that divides the output's channel tiles and every U >= 1 row-pairs a NEO with
    g_m = ceil(R / (U C)) M groups, each N group one rectangle of grid rows of its own (g_n ceil(g_m / grid_x) rows in
    all), the plan with the wave."""
    why = planes_reason(geo)
    if why:
        raise NotImplementedError(f"conv2d: {why}")
    C, m_b = threads.compute, PLANES_UNIT_TILE_ROWS
    units = -(-geo.m_t // m_b)
    best, refusals = None, []
    cuts = [(g_n, u) for g_n in range(1, geo.n_t + 1) if geo.n_t % g_n == 0 for u in range(1, units + 1)]
    seen = set()
    for g_n, u in cuts:
        q = u * C
        g_m = -(-units // q)
        rows = -(-g_m // grid_x)  # grid rows an N group
        if g_n * rows > grid_y:
            continue
        # One rectangle a group: on rows of its own (compact_placement, g_n > 1) rows x cols clusters; a single N group
        # lies row-major over the grid (whole rows, or part of one). The M groups are rounded up to fill it: one past
        # the call's last row-pair has no real row-pair (its clusters receive the wave and compute nothing).
        g_m = rows * -(-g_m // rows) if g_n > 1 else (g_m if g_m <= grid_x else rows * grid_x)
        if (g_n, g_m) in seen:
            continue
        seen.add((g_n, g_m))
        probe = PlanesPlan(geo, threads, g_m, g_n, q, m_b, True, True, grid_x)
        plan = replace(probe, geo=plane_geometry(geo, probe.shard_sticks))
        if not plan.wmc:
            refusals.append(
                f"{g_m}x{g_n}: PLANES with the weight multicast only (several M groups and a slice of "
                f"{art.WMC_MIN_SLICE_TILES} tiles or more)"
            )
            continue
        if plan.kw_hi:
            refusals.append(f"{g_m}x{g_n}: a slice of {geo.k_t * plan.n_b} tiles exceeds a ring")
            continue
        if plan.out_entries * geo.tile_bytes > art.RING_CAP:
            refusals.append(f"{g_m}x{g_n}: an output ring of {plan.out_entries} tiles exceeds a ring")
            continue
        if plan.footprint_bytes() > budget:
            refusals.append(f"{g_m}x{g_n}: {plan.footprint_bytes()} B > budget {budget} B")
            continue
        key = (*plan.rank(), plan.clusters)
        if best is None or key < best[0]:
            best = (key, plan)
    if best is None:
        raise NotImplementedError(f"conv2d: no PLANES plan fits: {'; '.join(refusals[:4]) or 'no cut on the grid'}")
    return best[1]


def planes_choice(geo, theirs, grid_x: int, grid_y: int, budget: int, *, weight_dtype, out_dram: bool):
    """The rule: a PLANES plan, or None for the op's own plan `theirs` (None where the op has no plan). `geo` is the
    call's geometry with a host input put in L1 (HOST_L1_SHARDS), None for an input on the device. PLANES where its
    predicates hold (planes_reason, planes_call_reason), a plan with the wave fits (choose_planes_plan; none does
    where, for example, a cluster's slice exceeds a ring), and it ranks under the op's plan: PlanesPlan.rank against conv2d_neon.op_rank, each (what
    the call takes, the busiest NEO's chain) in the op's tile weights. What decides: PLANES stages no band and gathers
    nothing (every window tile is unpacked from the cluster's own plane shard), lands only its slice on a cluster (a
    quarter of the weight with four N groups, each fed along its own grid row) and runs the snake; its output's last
    tiles are written after the whole K has landed."""
    if not PLANES or geo is None or planes_reason(geo) or planes_call_reason(weight_dtype, out_dram):
        return None
    try:
        plan = choose_planes_plan(geo, grid_x, grid_y, budget)
    except NotImplementedError:
        return None
    if theirs is None:
        return plan
    return plan if plan.rank() < op_rank(theirs) else None


# --- the host's upload ------------------------------------------------------------------------------------------------


def planes_cores(plan: PlanesPlan, grid_size):
    """Cluster (m, n) at index n g_m + m: the op's placement (each N group on grid rows of its own)."""
    return art.plan_cores(plan, grid_size)


def planes_input_memory_config(plan: PlanesPlan, grid_size):
    """The planes height-sharded in L1, shard n g_m + m (shard_sticks sticks) on cluster (m, n)."""
    shard = ttnn.ShardSpec(
        art.cores_to_set(planes_cores(plan, grid_size)),
        [plan.shard_sticks, plan.geo.c_in],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)


def plane_shards(x: "torch.Tensor", plan: PlanesPlan) -> "torch.Tensor":
    """The host input `x` ([N, H, W, C_in]) as the plan's plane shards, `[1, 1, clusters * shard_sticks, C_in]`: shard
    n g_m + m holds, plane by plane in (r, b) order, the plane's sticks [m G, m G + G + Q_r W_out), zeros past its end
    (see the module's head). Host work on a host tensor, like the weight's preparation."""
    import torch

    g = plan.geo
    G, S = plan.group_sticks, plan.shard_sticks
    out = torch.zeros((plan.g_m, S, g.c_in), dtype=x.dtype)
    jj_all = torch.arange(g.w_out)
    at = 0
    for r, q_r in plane_classes(g):
        rows = g.h_out + q_r
        ii = torch.arange(rows) * g.sh - g.pt + r
        ok_i = (ii >= 0) & (ii < g.h)
        length = G + q_r * g.w_out
        for b in range(g.kw):
            jj = jj_all * g.sw - g.pl + b
            ok_j = (jj >= 0) & (jj < g.w)
            plane = torch.zeros((g.n, rows, g.w_out, g.c_in), dtype=x.dtype)
            sub = x[:, ii[ok_i]][:, :, jj[ok_j]]
            plane[:, ok_i.nonzero().flatten()[:, None], ok_j.nonzero().flatten()[None, :]] = sub
            flat = plane.reshape(g.n * rows * g.w_out, g.c_in)
            for m in range(plan.g_m):
                piece = flat[m * G : m * G + length]
                out[m, at : at + piece.shape[0]] = piece
            at += length
    assert at == S
    return out.repeat(plan.g_n, 1, 1).reshape(1, 1, plan.clusters * S, g.c_in)


def planes_upload(input_tensor, plan: PlanesPlan, device):
    """The op's own copy of a host input for a PLANES plan: its tap planes, height-sharded into the L1 of the plan's
    clusters by a buffer write (no dispatch). The caller's tensor is not modified."""
    g = plan.geo
    x = ttnn.to_torch(input_tensor).reshape(g.n, g.h, g.w, g.c_in)
    return ttnn.from_torch(
        plane_shards(x, plan).contiguous(),
        dtype=input_tensor.dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=planes_input_memory_config(plan, device.compute_with_storage_grid_size()),
    )


# --- the program ---------------------------------------------------------------------------------------------------


def create_planes_artifacts(
    input_tensor, weight, bias, output, compute_config, plan: PlanesPlan, *, activation=None, tag_threads=False
):
    """(ProgramSpec, ProgramRunArgs, tensor indices) of one PLANES call. `input_tensor` is the uploaded plane tensor
    (planes_upload)."""
    if tag_threads:
        raise ValueError("conv2d: PLANES has no thread-tag probe")
    geo, threads = plan.geo, plan.threads
    C = threads.compute
    has_bias = bias is not None
    if has_bias != geo.has_bias:
        raise ValueError("conv2d: the plan was sized for another bias setting")
    if int(weight.shape[2]) != geo.k_t * TILE:
        raise ValueError(
            f"conv2d: the prepared weight has {int(weight.shape[2])} rows, the call's window {geo.k_t * TILE}"
        )
    if not plan.wmc or plan.kw_hi:
        raise ValueError("conv2d: a PLANES plan multicasts its weight slices (WMC), each in one ring")
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    cores = planes_cores(plan, grid)
    core_set = art.cores_to_set(cores)
    if art.wmc_pad_groups(plan, cores):
        raise ValueError("conv2d: a PLANES plan's N groups are one rectangle each")

    def ring(name, entries, dtype, borrowed_from=None):
        return E.DataflowBufferSpec(
            unique_id=name,
            entry_size=ttnn.tile_size(dtype),
            num_entries=entries,
            data_format_metadata=dtype,
            borrowed_from=borrowed_from,
        )

    dfbs = [
        ring("cb_band", plan.band_entries, input_tensor.dtype, borrowed_from="input"),
        ring("cb_weight", plan.weight_entries, weight.dtype),
        ring("cb_out_tiles", plan.out_entries, output.dtype),
    ]
    if has_bias:
        dfbs.append(ring("cb_bias", plan.bias_entries, bias.dtype))
    wave = plan.wave
    rowwait = wave != "pipe"  # the NEOs follow the wave K tile-row by K tile-row
    wmc_bias = plan.wmc_bias_inject
    wave_semaphores = art.WMC_SEMAPHORES if wave == "pipe" else WMC_HEAD_SEMAPHORES
    wave_semaphores = wave_semaphores + (art.WMC_BIAS_SEMAPHORES if wmc_bias else [])
    semaphores = [E.SemaphoreSpec(unique_id=s, target_nodes=core_set) for s in wave_semaphores]
    named = (
        [("input", input_tensor), ("weight", weight)] + ([("bias", bias)] if has_bias else []) + [("output", output)]
    )
    tensor_parameters = [E.TensorParameter(unique_id=n, spec=t.spec) for n, t in named]
    tensor_indices = {n: i for i, (n, _) in enumerate(named)}
    bias_def = {"CONV2D_HAS_BIAS": "1"} if has_bias else {}

    weight_bindings = [E.producer_of("cb_weight", "cb_weight")]
    weight_tensors = [E.TensorBinding(tensor_parameter_name="weight", accessor_name="weight")]
    if has_bias:
        weight_bindings.append(E.producer_of("cb_bias", "cb_bias"))
        weight_tensors.append(E.TensorBinding(tensor_parameter_name="bias", accessor_name="bias"))
    weight_hw = E.create_reader_datamovement_config()
    weight_hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(
        disable_dfb_implicit_sync_for=["cb_weight"] + (["cb_bias"] if has_bias else [])
    )
    col_start = {cores[n * plan.g_m + m]: n * plan.n_b for n in range(plan.g_n) for m in range(plan.g_m)}
    # The op's weight reader (the streamed head-first wave, or the PIPE one), the slice K-major.
    head = wave == "head"
    wmc_values = art.wmc_runtime_args(plan, device, cores, grid.x, {})
    assert not any(wmc_values.get("wmc_self", {}).values()), "PLANES: no member pulls its slice"
    shares = wmc_values["wmc_num_inj"]
    head_values = head_wave_args(plan, wmc_values, has_bias, rows=plan.head_rows) if head else {}
    wmc_values.pop("wmc_self", None)
    for name in art.WMC_PULL_ARGS:
        wmc_values.pop(name, None)
    wmc_dchain = any(wmc_values.get("wmc_dnext", {}).values())
    if wmc_dchain:
        semaphores += [E.SemaphoreSpec(unique_id=s, target_nodes=core_set) for s in art.WMC_DCHAIN_SEMAPHORES]
    else:
        for name in art.WMC_DCHAIN_ARGS:
            wmc_values.pop(name, None)
    if not wmc_bias:
        for name in art.WMC_BIAS_ARGS:
            wmc_values.pop(name, None)
    if head:  # the wave's arguments are its packed words (and the turn on DRAM, where the reads are chained)
        wmc_values = {**head_values, **({"wmc_dnext": wmc_values["wmc_dnext"]} if wmc_dchain else {})}
    weight_reader = E.KernelSpec(
        unique_id="weight_reader",
        hw_config=weight_hw,
        source=str(KERNEL_DIR / "conv2d_weight_reader.cpp"),
        num_threads=threads.weight_readers,
        compiler_options=E.KernelSpec.CompilerOptions(
            defines={
                **bias_def,
                "CONV2D_WMC": "1",
                **({"CONV2D_WMC_DCHAIN": "1"} if wmc_dchain else {}),
                **({"CONV2D_WMC_BIAS": "1"} if wmc_bias else {}),
                # the bias injector reads the bias's rows alone where the bias would hold share 0 back
                **({"CONV2D_WMC_BIAS_ROWS": "1"} if head and has_bias and head_bias_rows(plan, plan.head_rows) else {}),
                **({"CONV2D_WMC_HEAD": "1"} if head else {"CONV2D_WMC_PIPE": "1"}),
            }
        ),
        dfb_bindings=weight_bindings,
        tensor_bindings=weight_tensors,
        compile_time_args={
            "n_tiles": geo.n_t,
            "n_block_tiles": plan.n_b,
            "n_subblock_tiles": plan.n_sub,
            "k_lo_tiles": plan.k_lo,
            "kw_lo_tiles": plan.kw_lo,
            "k_tiles": geo.k_t,
        },
        semaphore_bindings=[
            E.KernelSpec.SemaphoreBinding(semaphore_spec_name=s, accessor_name=s)
            for s in wave_semaphores + (art.WMC_DCHAIN_SEMAPHORES if wmc_dchain else [])
        ],
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["col_start"]
            + (
                HEAD_WAVE_ARGS + (["wmc_dnext"] if wmc_dchain else [])
                if head
                else art.WMC_RUNTIME_ARGS
                + (art.WMC_DCHAIN_ARGS if wmc_dchain else [])
                + (art.WMC_BIAS_ARGS if wmc_bias else [])
            )
        ),
    )
    weight_args = {"col_start": col_start, **wmc_values}

    compute_bindings = [
        E.all_consumer_of("cb_band", "cb_band"),
        E.all_consumer_of("cb_weight", "cb_weight"),
        E.blocked_producer_of("cb_out_tiles", "cb_out_tiles", plan.blk),
    ]
    if has_bias:
        compute_bindings.append(E.all_consumer_of("cb_bias", "cb_bias"))
    unit_ct = {
        "compute_threads": C,
        "unit_tile_rows": plan.m_b,
        "n_block_tiles": plan.n_b,
        "n_subblock_tiles": plan.n_sub,
        "units_per_neo": plan.units_per_neo,
        "band_entries": plan.band_entries,
    }
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNEL_DIR / "conv2d_planes_compute.cpp"),
        hw_config=E.ComputeHardwareConfig(
            fpu_math_fidelity=compute_config.math_fidelity,
            sfpu_precision_mode=E.Precision.Approximate if compute_config.math_approx_mode else E.Precision.Precise,
            enable_32_bit_dest=bool(compute_config.fp32_dest_acc_en),
            double_buffer_dest=True,
        ),
        num_threads=C,
        compiler_options=E.KernelSpec.CompilerOptions(
            defines={**bias_def, **({"CONV2D_PLANES_ROWWAIT": "1"} if rowwait else {})}
        ),
        dfb_bindings=compute_bindings,
        compile_time_args={
            **unit_ct,
            "k_tiles": geo.k_t,
            "in_c_tiles": geo.c_in_t,
            "kernel_w": geo.kw,
            "taps": geo.taps,
            "stride_h": geo.sh,
            "out_w": geo.w_out,
            "activation": art.ACTIVATIONS[activation],
        },
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["pl_rows"] + ([] if rowwait else ["wmc_shares"])
        ),
    )
    # The writer hart: the plane shard handed to the NEOs, the output's blocks stored to DRAM.
    writer_hw = E.create_writer_datamovement_config()
    writer_hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(
        disable_dfb_implicit_sync_for=["cb_band", "cb_out_tiles"]
    )
    writer = E.KernelSpec(
        unique_id="writer",
        source=str(KERNEL_DIR / "conv2d_planes_writer.cpp"),
        hw_config=writer_hw,
        num_threads=PLANES_WRITERS,
        dfb_bindings=[
            E.producer_of("cb_band", "cb_band"),
            E.blocked_consumer_of("cb_out_tiles", "cb_out_tiles", plan.blk),
        ],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="output", accessor_name="output")],
        compile_time_args={**unit_ct, "m_tiles": geo.m_t, "n_tiles": geo.n_t},
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["pl_rows", "pl_row0", "col_start"]),
    )
    kernels = [weight_reader, compute, writer]
    spec = E.ProgramSpec(
        name="conv2d_planes",
        kernels=kernels,
        dataflow_buffers=dfbs,
        scratchpads=[],
        semaphores=semaphores,
        tensor_parameters=tensor_parameters,
        work_units=[E.WorkUnitSpec(name="main", kernels=[k.unique_id for k in kernels], target_nodes=core_set)],
    )
    pl_rows, pl_row0 = {}, {}
    for n in range(plan.g_n):
        for m in range(plan.g_m):
            core = cores[n * plan.g_m + m]
            first, real = plan.group_rounds(m)
            pl_rows[core], pl_row0[core] = real, first * plan.m_b
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel="weight_reader", runtime_arg_values=weight_args),
            E.KernelRunArgs(
                kernel="compute", runtime_arg_values={"pl_rows": pl_rows, **({} if rowwait else {"wmc_shares": shares})}
            ),
            E.KernelRunArgs(
                kernel="writer", runtime_arg_values={"pl_rows": pl_rows, "pl_row0": pl_row0, "col_start": col_start}
            ),
        ]
    )
    return spec, run_args, tensor_indices
