# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regime KSPLIT (split KSPLIT+WMC+FUSED2): K across clusters, the partial sums sent to their owners.

For a 1x1 window at stride 1 without padding on whole channel tiles (output position p reads input stick p), a bfloat16
input from the host, bfloat16 weights, a 16-bit accumulator, with the output in L1 (the output of a convolution that
is one matrix product is where the op puts it):

  grid     g_m M groups x g_k K groups; cluster (m, k) on core (x = m, y = k): K group k is grid row k (one rectangle
           for its wave), M group m grid column m.
  input    uploaded ONCE, block-sharded in L1 (ShardOrientation.COL_MAJOR: shard (m, k) on core (m, k)): cluster (m, k)
           holds M group m's sticks x K slice k's channels, Q row-pairs (64 sticks each) x C_in / g_k channels. Every
           window tile is unpacked in place from that shard (cb_band borrowed from the input; UNPACR_TILIZE, row pitch
           the shard's stick): no gather, no tilize, no window crosses the NoC.
  weight   K group k's slice W[K_k, all N] (K_s x N_t tiles, one ALL ring) multicast down its g_m members by the op's
           wave; its slots block-major in the order the passes take the blocks (conv2d_weight_reader.cpp,
           CONV2D_WSLOT + CONV2D_KSPLIT: slot (j K_s + kk) N_blk + d is weight tile (k K_s + kk, b_j N_blk + d),
           b_j = (k + 1 + j) mod g_k), so the passes follow the shares as they land.
  NEOs     M-dealt: NEO t takes the cluster's row-pairs q = u C + t (U a NEO, Q = U C a cluster). Its work is g_k
           PASSES over the output's N blocks (N_blk = N_t / g_k channel tiles each, one fill of DEST: 2 x N_blk
           accumulators over the cluster's K slice: the op's one-entry fused two-tile-row unit, the snake with walks in
           turn), block (k + 1 + j) mod g_k at pass j: the other K groups' blocks first, its own last.
  partials a pass j < g_k - 1 packs its 2 x N_blk partial tiles (bfloat16: a 16-bit DEST holds nothing more) into
           cb_send; the xfer hart writes each block into the owner's cb_recv (cluster (m, b_j), the same L1 address on
           every core) and counts the pass there (semaphore ks_p<j>). The owner (m, k), at its last pass, preloads the
           bias, runs its own products, then adds the g_k - 1 partials onto its accumulators: identity-tile products
           (I x P: the identity in SrcB by the fused unpack, P in SrcA), exact for bfloat16 operands at any fidelity
           (Float16_b carries no low mantissa bits: one phase is the whole product; tt_llk_quasar cmath_common.h),
           and packs the output in place into its own shard.
  output   block-sharded in L1 (COL_MAJOR: shard (m, b) on core (m, b)), Q row-pairs x N_blk channel tiles a shard,
           packed in place (cb_out_tiles borrowed); the op's writer returns the credits (CONV2D_OUT_DIRECT).

Dummy row-pairs (q >= the cluster's real row-pairs, in the last M group) are computed on the shard's unused rows and
never sent, waited for or stored outside the shard's padding.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import ttnn

from . import conv2d_program_artifacts as art
from .conv2d_padgrid import snake_weight

E = ttnn.experimental
TILE = art.TILE
KERNEL_DIR = Path(__file__).parent / "kernels"

# --- the split's knobs ---
KSPLIT = True  # the rule may take the split
KSPLIT_UNIT_TILE_ROWS = 2  # the fused unit's tile-rows (the snake needs two)
KSPLIT_XFER_THREADS = 1  # one hart sends the partials, receives them, and hands the band and the identity to the NEOs
KSPLIT_WRITERS = 1  # the op's writer returning the borrowed output's credits
KSPLIT_MAX_GROUPS = 4  # semaphores ks_p0.. and owner arguments ks_own0..: at most this many K groups
KSPLIT_SEMAPHORES = [f"ks_p{s}" for s in range(KSPLIT_MAX_GROUPS - 1)]
KSPLIT_OWNER_ARGS = [f"ks_own{b}" for b in range(KSPLIT_MAX_GROUPS)]
# The wave of a KSPLIT plan (the op's wave with its DRAM reads under its multicasts, CONV2D_WMC_PIPE; its knobs taken
# per K group). KSPLIT_DRAM_READERS: a K group's injectors reading DRAM at once (the op's wmc_dram_readers gives 1 for
# four weight groups); two: one reader is slower, and so are three and four. KSPLIT_SHARES_PER_MEMBER: a group's slice
# cut into as many shares as it has members (the op's WMC_SHARE_TILES gives fewer and larger ones: 4 of 64 tiles where
# 7 members share a slice of 256), so the passes start on smaller shares and the last pass's tail after the last share
# is shorter.
KSPLIT_DRAM_READERS = 2
KSPLIT_SHARES_PER_MEMBER = True
# W_FUSED_PASS: a pass's fixed work (bias preload, unpack and math inits, pack, release) in the rule's unit (one matmul
# tile pair on one NEO = 1), as NEON's rule counts it.
W_FUSED_PASS = 290 / 32
# W_ADD: one identity product of the owner's adds (each unpacks a fresh SrcA tile), in the same unit.
W_ADD = 1.0
# KSPLIT_FIXED_TILES: what a KSPLIT call takes beyond its rank's terms, less what the plan it is ranked against does,
# in the same unit: its program's own fixed work and the passes its wave does not hide. ksplit_choice adds it to
# KSPLIT's side, so KSPLIT is taken where its terms rank it under the other plan by more than this (YOLOv8l's 1x1 from
# 1024 to 256 channels at 40 x 40 stays with NEON; the wider 1x1s to 512 channels at 40 x 40 go to KSPLIT).
KSPLIT_FIXED_TILES = 218

SPLIT = "KSPLIT+WMC+FUSED2"

# The op's writer returns the output's credits. It is not folded into the xfer hart (a program without a writer
# kernel): that is faster on some calls and slower on others.


def ksplit_reason(geo, C: int = art.THREAD_PLAN.compute) -> str | None:
    """Why KSPLIT cannot take the call (None: it can). `geo` is the call's geometry with its input where the op puts a
    host input in L1 (the plan re-shards it)."""
    if geo.taps != 1 or (geo.sh, geo.sw) != (1, 1) or (geo.pt, geo.pb, geo.pl, geo.pr) != (0, 0, 0, 0):
        return "KSPLIT: a 1x1 window at stride 1 without padding"
    if geo.c_in % TILE:
        return "KSPLIT: input channels a multiple of 32"
    if geo.tiled or geo.host_upload != art.HOST_L1_SHARDS:
        return "KSPLIT: a row-major input from the host (the op uploads it block-sharded)"
    if geo.elem_bytes != 2 or geo.tile_bytes != 2048:
        return "KSPLIT: a bfloat16 input (partials of a 16-bit accumulator, added exactly)"
    if geo.fp32_dest_acc_en:
        return "KSPLIT: a 16-bit accumulator (its partials are exact in bfloat16; a 32-bit one's are not at LoFi)"
    if geo.m % TILE:
        # The output is block-sharded; tt-metal's ttnn.to_layout(ROW_MAJOR) of a block-sharded tile tensor whose rows
        # end inside a tile returns wrong rows from the last tile-row of the first shard on (seen with 400 rows in
        # shards of 256 on 2 x 4 cores: the row-major result is wrong where the tile output is right).
        return "KSPLIT: output rows a whole number of tiles (the block-sharded output's untilize in tt-metal)"
    return None


def ksplit_call_reason(weight_dtype, shard_layout, memory_config) -> str | None:
    """Why KSPLIT cannot take the call for what is not its geometry (None: it can): the prepared weight in bfloat16 (the
    owner's identity products unpack a bfloat16 partial in the weight's SrcA format), and an output whose placement is
    the op's choice (no `shard_layout`, no `memory_config`), which KSPLIT block-shards."""
    if weight_dtype != ttnn.bfloat16:
        return "KSPLIT: bfloat16 weights"
    if shard_layout is not None or memory_config is not None:
        return "KSPLIT: an output placed where the op chooses (no shard_layout, no memory_config)"
    return None


def k_groups_of(geo, dest: int):
    """The K group counts KSPLIT can cut the call into: g_k divides the input's channel tiles and the output's channel
    tiles, an owner's block of N_t / g_k tiles is one DEST pass of two tile-rows (2 N_blk <= DEST), at most
    KSPLIT_MAX_GROUPS."""
    return [
        g
        for g in range(2, KSPLIT_MAX_GROUPS + 1)
        if geo.c_in_t % g == 0 and geo.n_t % g == 0 and 2 * (geo.n_t // g) <= dest
    ]


@dataclass(frozen=True)
class KsplitPlan(art.Plan):
    """A KSPLIT plan. `geo` is the K SLICE's geometry (C_in / g_k channels: k_t is the cluster's K_s, stick_bytes the
    shard's stick), `full` the call's. g_n is g_k: the op's wave sees the K groups as its weight groups (cores
    n g_m + m, the compact placement: group n on grid row n). `rounds_per_group` counts ROW-PAIRS a cluster (Q = U C).
    """

    g_k: int = 2
    full: art.Geometry | None = None

    # --- the dealing ---
    @property
    def n_b(self) -> int:  # the cluster's partials span the whole C_out
        return self.geo.n_t

    @property
    def num_rounds(self) -> int:  # the call's row-pairs
        return -(-self.geo.m_t // self.m_b)

    @property
    def mb2(self) -> bool:
        return True

    @property
    def n_blk(self) -> int:  # an owner's block of channel tiles: one pass
        return self.geo.n_t // self.g_k

    @property
    def n_sub(self) -> int:
        return self.n_blk

    @property
    def units_per_neo(self) -> int:  # U: row-pairs a NEO a pass
        return self.rounds_per_group // self.C

    @property
    def wmc_shares(self) -> int:
        if KSPLIT_SHARES_PER_MEMBER:
            return max(1, min(self.g_m, self.geo.k_t * self.n_b // art.WMC_SHARE_MIN_TILES))
        return super().wmc_shares

    @property
    def wmc_dram_readers(self) -> int:
        return KSPLIT_DRAM_READERS

    @property
    def blk(self) -> int:  # a pass's tiles: 2 x N_blk
        return self.m_b * self.n_blk

    # --- the weight ring's order (conv2d_weight_reader.cpp, CONV2D_WSLOT + CONV2D_KSPLIT) ---
    @property
    def wslot(self) -> bool:
        return True

    @property
    def wslot_group_tiles(self) -> int:
        return self.n_blk

    @property
    def wslot_run_tiles(self) -> int:
        return self.n_blk

    @property
    def wslot_run_pitch(self) -> int:
        return self.n_blk

    # --- rings ---
    @property
    def band_entries(self) -> int:  # the input's shard, borrowed: Q row-pairs x 64 sticks x K_s tiles' widths
        return self.rounds_per_group * self.m_b * self.geo.k_t

    @property
    def window_depth_blocks(self) -> int:
        return 0

    @property
    def out_shard_rows(self) -> int:
        return self.rounds_per_group * self.m_b * TILE

    @property
    def out_entries(self) -> int:  # the owner's output shard (borrowed)
        return self.rounds_per_group * self.blk

    @property
    def send_entries(self) -> int:  # every pass but the last, every row-pair: no slot is reused
        return (self.g_k - 1) * self.rounds_per_group * self.blk

    @property
    def recv_entries(self) -> int:
        return self.send_entries

    @property
    def out_in_place(self) -> bool:
        return True

    @property
    def out_shadow(self) -> bool:
        return False

    def ring_bytes(self) -> int:
        """The rings of the op's own (the band and the output are the tensors' shards, counted in footprint_bytes)."""
        g = self.geo
        return g.tile_bytes * (
            self.weight_entries + (self.bias_entries if g.has_bias else 0) + self.send_entries + self.recv_entries + 1
        )

    def footprint_bytes(self) -> int:
        g = self.geo
        return (
            self.ring_bytes()
            + self.band_entries * g.tile_bytes
            + self.out_shard_rows * self.n_blk * TILE * self.full.elem_bytes
        )

    # --- the rule's terms ---
    def limit_terms(self) -> dict:
        """The op's terms as a KSPLIT plan incurs them (relative tile weights): the busiest NEO's snake products over
        g_k passes of its U row-pairs and the owner's identity products; nothing gathered or staged (the window is the
        input's shard); the cluster's slice; the part's DRAM (the weight once)."""
        g = self.geo
        engine = (
            self.units_per_neo * self.g_k * self.m_b * g.k_t * self.n_blk * snake_weight(self.n_sub)
            + self.units_per_neo * (self.g_k - 1) * self.blk * W_ADD
        )
        weight = g.k_t * self.n_b * art.W_DRAM_CLUSTER
        part = self.full.k_t * self.full.n_t * art.W_DRAM_PART
        return {"engine": engine, "gather": 0.0, "weight": weight, "stage": 0.0, "part": part}

    def land(self) -> float:
        """What a cluster's NoC interface lands (W_COPY a tile): its slice, the bias, and the partials of its own block
        from the g_k - 1 other K groups."""
        g = self.geo
        return (g.k_t * self.n_b + (self.n_b if g.has_bias else 0) + self.recv_entries) * art.W_COPY

    def chain(self) -> float:
        """The busiest NEO's chain: its products, its adds and its passes' fixed work."""
        return self.limit_terms()["engine"] + self.units_per_neo * self.g_k * W_FUSED_PASS

    def rank(self) -> tuple:
        return max(self.chain(), self.land(), self.limit_terms()["part"]), self.chain()

    def knobs(self) -> dict:
        base = super().knobs()
        base.update(
            {
                "g_k": self.g_k,
                "k_slice_tiles": self.geo.k_t,
                "n_block_tiles": self.n_blk,
                "n_subblock_tiles": self.n_sub,
                "units_per_neo": self.units_per_neo,
                "band_entries": self.band_entries,
                "send_entries": self.send_entries,
                "recv_entries": self.recv_entries,
                "wslot_group_tiles": self.wslot_group_tiles,
                "wslot_run_tiles": self.wslot_run_tiles,
                "wslot_run_pitch": self.wslot_run_pitch,
                "WINDOW_DEPTH_BLOCKS": 0,
                "window_block_entries": 0,
                "band_chunked": False,
                "thread_plan": [KSPLIT_XFER_THREADS, self.C, KSPLIT_WRITERS, self.threads.weight_readers],
                "host_upload": "l1_block_shards",
            }
        )
        return base


def slice_geometry(geo, g_k: int, rows_per_group: int):
    """The K slice's geometry of a host input put in L1 block shards: C_in / g_k channels a stick at the shard's
    aligned pitch, `rows_per_group` sticks a shard."""
    c_in = geo.c_in // g_k
    align = ttnn.get_l1_alignment()
    pitch = -(-c_in * geo.elem_bytes // align) * align
    return replace(
        geo,
        c_in=c_in,
        in_pitch=pitch,
        in_shard_rows=rows_per_group,
        in_shard_bytes=rows_per_group * pitch,
        in_shards_by_plan=True,
    )


def choose_ksplit_plan(
    geo, grid_x: int, grid_y: int, budget: int, threads=art.THREAD_PLAN, g_k: int | None = None
) -> KsplitPlan:
    """The best KSPLIT plan of the call by (KsplitPlan.rank, clusters), or NotImplementedError naming what failed.
    Tried: every g_k of k_groups_of (or the one given) and every U >= 1 row-pairs a NEO with g_m = ceil(R / (U C))
    M groups on the grid's columns (g_m <= grid_x, g_k <= grid_y), the plan with the wave."""
    why = ksplit_reason(geo, threads.compute)
    if why:
        raise NotImplementedError(f"conv2d: {why}")
    C, m_b = threads.compute, KSPLIT_UNIT_TILE_ROWS
    units = -(-geo.m_t // m_b)
    dest = art.dest_tiles(geo.fp32_dest_acc_en)
    best, refusals = None, []
    for gk in [g_k] if g_k else k_groups_of(geo, dest):
        if gk > grid_y or geo.c_in_t % gk or geo.n_t % gk or 2 * (geo.n_t // gk) > dest:
            refusals.append(f"g_k {gk}: not a cut of {geo.c_in_t} x {geo.n_t} tiles on {grid_y} grid rows")
            continue
        seen = set()
        for u in range(1, units + 1):
            q = u * C
            g_m = -(-units // q)
            if g_m in seen or g_m > grid_x:
                continue
            seen.add(g_m)
            sgeo = slice_geometry(geo, gk, q * m_b * TILE)
            plan = KsplitPlan(sgeo, threads, g_m, gk, q, m_b, False, True, grid_x, g_k=gk, full=geo)
            if not plan.wmc:
                refusals.append(f"{g_m}x{gk}: KSPLIT with the weight multicast only (several M groups)")
                continue
            if plan.weight_entries * sgeo.tile_bytes > art.RING_CAP:
                refusals.append(f"{g_m}x{gk}: a slice of {plan.weight_entries} tiles exceeds a ring")
                continue
            if max(plan.send_entries, plan.band_entries, plan.out_entries) * sgeo.tile_bytes > art.RING_CAP:
                refusals.append(f"{g_m}x{gk}: a partials, band or output ring exceeds a ring")
                continue
            if plan.footprint_bytes() > budget:
                refusals.append(f"{g_m}x{gk}: {plan.footprint_bytes()} B > budget {budget} B")
                continue
            key = (*plan.rank(), plan.clusters)
            if best is None or key < best[0]:
                best = (key, plan)
    if best is None:
        raise NotImplementedError(f"conv2d: no KSPLIT plan fits: {'; '.join(refusals[:4]) or 'no K cut'}")
    return best[1]


def ksplit_cores(plan: KsplitPlan):
    """Cluster (m, k) at logical core (m, k), index k g_m + m (the op's wave groups: group n = K group k)."""
    return [ttnn.CoreCoord(m, k) for k in range(plan.g_k) for m in range(plan.g_m)]


def _grid_set(plan: KsplitPlan):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(plan.g_m - 1, plan.g_k - 1))})


def ksplit_input_memory_config(plan: KsplitPlan):
    """The input block-sharded in L1, shard (m, k) on core (m, k): Q row-pairs of sticks x K slice k's channels."""
    shard = ttnn.ShardSpec(_grid_set(plan), [plan.out_shard_rows, plan.geo.c_in], ttnn.ShardOrientation.COL_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, shard)


def ksplit_output_memory_config(plan: KsplitPlan):
    """The output block-sharded in L1, shard (m, b) on core (m, b), the owner of N block b of M group m."""
    shard = ttnn.ShardSpec(_grid_set(plan), [plan.out_shard_rows, plan.n_blk * TILE], ttnn.ShardOrientation.COL_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, shard)


def ksplit_choice(geo, theirs, grid_x: int, grid_y: int, budget: int, *, weight_dtype, shard_layout, memory_config):
    """The rule: a KSPLIT plan, or None for the op's own plan `theirs` (NEON's where neon_choice took it; None where
    the op has no plan). `geo` is the call's geometry with a host input put in L1 (HOST_L1_SHARDS), None for an input
    on the device. KSPLIT where its predicates hold, a plan fits, and it ranks under the op's plan: KsplitPlan.rank
    against NeonPlan.rank or conv2d_neon.op_rank, each (what the call takes, the busiest NEO's chain) in the op's tile
    weights, KSPLIT's with KSPLIT_FIXED_TILES added. What decides: KSPLIT lands 1 / g_k of the weight on each cluster
    and gathers nothing (the window is the input's own block), at the cost of g_k passes a row-pair and the partials
    (g_k - 1 of every output tile) landing at their owners; it wins where the weight slice or the gathered windows
    bind the op's plan (YOLOv8l's 1x1s from 2048 and from 1280 to 512 channels)."""
    if not KSPLIT or geo is None or ksplit_reason(geo) or ksplit_call_reason(weight_dtype, shard_layout, memory_config):
        return None
    try:
        plan = choose_ksplit_plan(geo, grid_x, grid_y, budget)
    except NotImplementedError:
        return None
    if theirs is None:
        return plan
    from .conv2d_neon import NeonPlan, op_rank

    base = theirs.rank() if isinstance(theirs, NeonPlan) else op_rank(theirs)
    limit, chain = plan.rank()
    return plan if (limit + KSPLIT_FIXED_TILES, chain) < base else None


# --- the program ---------------------------------------------------------------------------------------------------


def create_ksplit_artifacts(
    input_tensor, weight, bias, output, compute_config, plan: KsplitPlan, *, activation=None, tag_threads=False
):
    """(ProgramSpec, ProgramRunArgs, tensor indices) of one KSPLIT call."""
    if tag_threads:
        raise ValueError("conv2d: KSPLIT has no thread-tag probe")
    geo, full, threads = plan.geo, plan.full, plan.threads
    C = threads.compute
    has_bias = bias is not None
    if has_bias != full.has_bias:
        raise ValueError("conv2d: the plan was sized for another bias setting")
    if int(weight.shape[2]) != full.k_t * TILE:
        raise ValueError(
            f"conv2d: the prepared weight has {int(weight.shape[2])} rows, the call's window {full.k_t * TILE}"
        )
    if not plan.wmc:
        raise ValueError("conv2d: a KSPLIT plan multicasts its weight slices (WMC)")
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    cores = ksplit_cores(plan)
    core_set = _grid_set(plan)
    noc_xy = lambda core: (lambda w: (w.x << 16) | w.y)(device.worker_core_from_logical_core(core))

    def ring(name, entries, dtype, borrowed_from=None):
        return E.DataflowBufferSpec(
            unique_id=name,
            entry_size=ttnn.tile_size(dtype),
            num_entries=entries,
            data_format_metadata=dtype,
            borrowed_from=borrowed_from,
        )

    part_dtype = ttnn.bfloat16  # a 16-bit DEST's values, exactly
    dfbs = [
        ring("cb_band", plan.band_entries, input_tensor.dtype, borrowed_from="input"),
        ring("cb_weight", plan.weight_entries, weight.dtype),
        ring("cb_send", plan.send_entries, part_dtype),
        ring("cb_recv", plan.recv_entries, part_dtype),
        ring("cb_ident", 1, input_tensor.dtype),
        ring("cb_out_tiles", plan.out_entries, output.dtype, borrowed_from="output"),
    ]
    if has_bias:
        dfbs.append(ring("cb_bias", plan.bias_entries, bias.dtype))
    wmc_bias = plan.wmc_bias_inject
    ks_sems = KSPLIT_SEMAPHORES  # all of them: the xfer kernel names each (an unused one stays 0)
    semaphores = [
        E.SemaphoreSpec(unique_id=s, target_nodes=core_set)
        for s in art.WMC_SEMAPHORES + (art.WMC_BIAS_SEMAPHORES if wmc_bias else []) + ks_sems
    ]
    named = (
        [("input", input_tensor), ("weight", weight)] + ([("bias", bias)] if has_bias else []) + [("output", output)]
    )
    tensor_parameters = [E.TensorParameter(unique_id=n, spec=t.spec) for n, t in named]
    tensor_indices = {n: i for i, (n, _) in enumerate(named)}
    bias_def = {"CONV2D_HAS_BIAS": "1"} if has_bias else {}

    # The xfer hart: the band and the identity handed to the NEOs, the partials out and in.
    xfer_hw = E.create_reader_datamovement_config()
    xfer_hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(
        disable_dfb_implicit_sync_for=["cb_band", "cb_ident", "cb_send", "cb_recv"]
    )
    xfer = E.KernelSpec(
        unique_id="xfer",
        source=str(KERNEL_DIR / "conv2d_ksplit_xfer.cpp"),
        hw_config=xfer_hw,
        num_threads=KSPLIT_XFER_THREADS,
        dfb_bindings=[
            E.producer_of("cb_band", "cb_band"),
            E.producer_of("cb_ident", "cb_ident"),
            E.blocked_consumer_of("cb_send", "cb_send", plan.blk),
            E.producer_of("cb_recv", "cb_recv"),
        ],
        compile_time_args={
            "compute_threads": C,
            "k_groups": plan.g_k,
            "units_per_neo": plan.units_per_neo,
            "n_block_tiles": plan.n_blk,
            "band_entries": plan.band_entries,
        },
        semaphore_bindings=[E.KernelSpec.SemaphoreBinding(semaphore_spec_name=s, accessor_name=s) for s in ks_sems],
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["ks_k", "ks_rows"] + KSPLIT_OWNER_ARGS),
    )

    # The weight reader: the op's kernel (the wave), the slots block-major in pass order (CONV2D_WSLOT +
    # CONV2D_KSPLIT: K group k's rows from k K_s, its blocks from k + 1 on).
    weight_bindings = [E.producer_of("cb_weight", "cb_weight")]
    weight_tensors = [E.TensorBinding(tensor_parameter_name="weight", accessor_name="weight")]
    if has_bias:
        weight_bindings.append(E.producer_of("cb_bias", "cb_bias"))
        weight_tensors.append(E.TensorBinding(tensor_parameter_name="bias", accessor_name="bias"))
    weight_hw = E.create_reader_datamovement_config()
    pads = art.wmc_pad_groups(plan, cores)
    assert not pads, "KSPLIT: a K group is one grid row, its own rectangle"
    wmc_values = art.wmc_runtime_args(plan, device, cores, grid.x, {})
    assert not any(wmc_values.get("wmc_self", {}).values()), "KSPLIT: no member pulls its slice"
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
    weight_hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(
        disable_dfb_implicit_sync_for=["cb_weight"] + (["cb_bias"] if has_bias else [])
    )
    weight_reader = E.KernelSpec(
        unique_id="weight_reader",
        hw_config=weight_hw,
        source=str(KERNEL_DIR / "conv2d_weight_reader.cpp"),
        num_threads=threads.weight_readers,
        compiler_options=E.KernelSpec.CompilerOptions(
            defines={
                **bias_def,
                "CONV2D_WMC": "1",
                "CONV2D_WSLOT": "1",
                "CONV2D_KSPLIT": "1",
                **({"CONV2D_WMC_DCHAIN": "1"} if wmc_dchain else {}),
                **({"CONV2D_WMC_BIAS": "1"} if wmc_bias else {}),
                **({"CONV2D_WMC_PIPE": "1"} if plan.wmc_pipe else {}),
            }
        ),
        dfb_bindings=weight_bindings,
        tensor_bindings=weight_tensors,
        compile_time_args={
            "n_tiles": geo.n_t,
            "n_block_tiles": plan.n_b,
            "n_subblock_tiles": plan.n_sub,
            "k_lo_tiles": geo.k_t,
            "kw_lo_tiles": geo.k_t,
            "k_tiles": geo.k_t,
            "wslot_group_tiles": plan.wslot_group_tiles,
            "wslot_run_tiles": plan.wslot_run_tiles,
            "wslot_run_pitch": plan.wslot_run_pitch,
            "ks_groups": plan.g_k,
        },
        semaphore_bindings=[
            E.KernelSpec.SemaphoreBinding(semaphore_spec_name=s, accessor_name=s)
            for s in art.WMC_SEMAPHORES
            + (art.WMC_DCHAIN_SEMAPHORES if wmc_dchain else [])
            + (art.WMC_BIAS_SEMAPHORES if wmc_bias else [])
        ],
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["col_start", "ks_k0", "ks_rot"]
            + art.WMC_RUNTIME_ARGS
            + (art.WMC_DCHAIN_ARGS if wmc_dchain else [])
            + (art.WMC_BIAS_ARGS if wmc_bias else [])
        ),
    )

    compute_bindings = [
        E.all_consumer_of("cb_band", "cb_band"),
        E.all_consumer_of("cb_weight", "cb_weight"),
        E.blocked_producer_of("cb_send", "cb_send", plan.blk),
        E.all_consumer_of("cb_recv", "cb_recv"),
        E.all_consumer_of("cb_ident", "cb_ident"),
        E.blocked_producer_of("cb_out_tiles", "cb_out_tiles", plan.blk),
    ]
    if has_bias:
        compute_bindings.append(E.all_consumer_of("cb_bias", "cb_bias"))
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNEL_DIR / "conv2d_ksplit_compute.cpp"),
        hw_config=E.ComputeHardwareConfig(
            fpu_math_fidelity=compute_config.math_fidelity,
            sfpu_precision_mode=E.Precision.Approximate if compute_config.math_approx_mode else E.Precision.Precise,
            enable_32_bit_dest=bool(compute_config.fp32_dest_acc_en),
            double_buffer_dest=True,
        ),
        num_threads=C,
        compiler_options=E.KernelSpec.CompilerOptions(defines=bias_def),
        dfb_bindings=compute_bindings,
        compile_time_args={
            "compute_threads": C,
            "unit_tile_rows": plan.m_b,
            "k_tiles": geo.k_t,
            "n_tiles": geo.n_t,
            "n_block_tiles": plan.n_blk,
            "k_groups": plan.g_k,
            "units_per_neo": plan.units_per_neo,
            "band_entries": plan.band_entries,
            "activation": art.ACTIVATIONS[activation],
        },
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["ks_k", "wmc_shares"]),
    )
    # The writer: the op's kernel on its borrowed-shard path (CONV2D_OUT_DIRECT): one block (a row-pair's 2 x N_blk
    # tiles) a NEO and unit, popped in order; it moves no byte.
    writer_hw = E.create_writer_datamovement_config()
    writer_hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(
        disable_dfb_implicit_sync_for=["cb_out_tiles"]
    )
    writer = E.KernelSpec(
        unique_id="writer",
        source=str(KERNEL_DIR / "conv2d_writer.cpp"),
        hw_config=writer_hw,
        num_threads=KSPLIT_WRITERS,
        compiler_options=E.KernelSpec.CompilerOptions(defines={"CONV2D_OUT_BLOCKED": "1", "CONV2D_OUT_DIRECT": "1"}),
        dfb_bindings=[E.blocked_consumer_of("cb_out_tiles", "cb_out_tiles", plan.blk)],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="output", accessor_name="output")],
        compile_time_args={
            "reader_threads": KSPLIT_XFER_THREADS,
            "compute_threads": C,
            "writer_threads": KSPLIT_WRITERS,
            "unit_tile_rows": plan.m_b,
            "m_tiles": geo.m_t,
            "n_tiles": geo.n_t,
            "n_block_tiles": plan.n_blk,
            "n_subblock_tiles": plan.n_sub,
        },
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_rounds", "round_start", "col_start"]),
    )
    kernels = [xfer, weight_reader, compute, writer]
    spec = E.ProgramSpec(
        name="conv2d_ksplit",
        kernels=kernels,
        dataflow_buffers=dfbs,
        scratchpads=[],
        semaphores=semaphores,
        tensor_parameters=tensor_parameters,
        work_units=[E.WorkUnitSpec(name="main", kernels=[k.unique_id for k in kernels], target_nodes=core_set)],
    )
    ks_k, ks_rows, col_start, k0, rot, rounds, rstart = {}, {}, {}, {}, {}, {}, {}
    owners = {name: {} for name in KSPLIT_OWNER_ARGS}
    for k in range(plan.g_k):
        for m in range(plan.g_m):
            core = cores[k * plan.g_m + m]
            _, real = plan.group_rounds(m)
            ks_k[core], ks_rows[core], col_start[core] = k, real, 0
            k0[core], rot[core] = k * geo.k_t, (k + 1) % plan.g_k
            rounds[core], rstart[core] = plan.units_per_neo, 0
            for b in range(KSPLIT_MAX_GROUPS):
                owners[f"ks_own{b}"][core] = noc_xy(ttnn.CoreCoord(m, b)) if b < plan.g_k else 0
    shares = wmc_values["wmc_num_inj"]
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel="xfer", runtime_arg_values={"ks_k": ks_k, "ks_rows": ks_rows, **owners}),
            E.KernelRunArgs(
                kernel="weight_reader",
                runtime_arg_values={"col_start": col_start, "ks_k0": k0, "ks_rot": rot, **wmc_values},
            ),
            E.KernelRunArgs(kernel="compute", runtime_arg_values={"ks_k": ks_k, "wmc_shares": shares}),
            E.KernelRunArgs(
                kernel="writer",
                runtime_arg_values={"num_rounds": rounds, "round_start": rstart, "col_start": col_start},
            ),
        ]
    )
    return spec, run_args, tensor_indices
