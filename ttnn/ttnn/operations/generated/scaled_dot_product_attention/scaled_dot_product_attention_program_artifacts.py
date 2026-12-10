# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Metal 2.0 program artifacts for scaled_dot_product_attention, regime `resident`.

One cluster holds the keys and values of one K/V segment (b, c) resident in two ALL rings: one DRAM read per
cluster, seen by all of its NEOs. The query rows of the segment's g query heads (or causal pairs of rows) are
the units of work: they are cut into chunks of whole rounds of C units, chunks are dealt to clusters, and each
NEO computes its rows end to end with a two-pass softmax over a resident score row:

    scale_q -> qk_scores (+ causal mask on the diagonal tile) -> row_max -> exp (in place) -> pv_normalize

A call whose NEOs have two rows or more of a chunk (t3_applies) takes the TRISC3 compute kernel
(kernels/scaled_dot_product_attention_compute_t3.cpp): the exponential runs on each NEO's fourth thread
through the SrcS pipeline and overlaps the math thread's FPU work, over two score rings alternating by row. A call with
one row a NEO takes the kernel above (the math thread exponentiates in DEST): it has no next row to overlap.

Every knob of the blocking (block sizes, DEST subblocks, ring depths) is one host constant or one value derived here,
and goes to the kernels as a compile-time argument; the grid is the run-time query. The deal (`Deal`) is the same
closed form in the three kernels (kernels/sdpa_deal.hpp) and here.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
E = ttnn.experimental

# ---------------------------------------------------------------------------
# The thread plan: one reader hart for the queries, one for the keys (a cluster's first row waits for its K, so K is
# that hart's first read), one for the values (on the queries' hart they would go in front of every NEO's second row's
# Q), four NEOs, one writer hart and one hart that writes the constant tiles. The op is compute-bound (the accurate
# exponential), so C = 4. The one place it is stated.
# ---------------------------------------------------------------------------
THREAD_PLAN = {"reader": 1, "k_reader": 1, "v_reader": 1, "compute": 4, "writer": 1, "constants": 1}
FREE_DM_HARTS = 6  # the DM harts of a cluster a program may use: DM0 serves the ring interrupts, DM1 the remapper

# ---------------------------------------------------------------------------
# The knobs of the blocking: block sizes and ring depths.
# ---------------------------------------------------------------------------
Q_BLOCK_TILES = 1  # query tile-rows per block op (clamped by the ring cap, `q_block_tiles`)
Q_DEPTH_ROWS = 2  # cb_q_tiles: row blocks in flight per NEO (the reader fetches the next while one computes)
OUT_DEPTH_SUBBLOCKS = 2  # cb_out_tiles: PV subblocks in flight per NEO (out_depth_tiles = this * pv_subblock_tiles)
DEST_SLOTS_FP32 = 4  # DEST tiles of one half-sync section with a 32-bit accumulator
DEST_SLOTS_FP16 = 8  # ... with a 16-bit accumulator

# Test-only: (x, y) of a smaller grid than the device's, so a test can pin the deal (chunks per cluster, segment
# switches, causal pairs). None: the device's grid, the run-time query.
GRID_OVERRIDE = None

# Limits of the mechanisms. No run-time query exists for them.
DFB_RING_MAX_BYTES = 1_048_560
L1_RESERVE_BYTES = 32_768  # headroom kept off the unreserved budget
MAX_TXN_BATCH = 255  # implicit-sync txn batch: a uint8 in the ring's descriptor (dataflow_buffer.cpp)
NUM_TXN_IDS = 4

TILE_HW = 32
CONST_DTYPE = ttnn.bfloat16  # the constant tiles: causal mask, ones column, reduce scaler
NEG_BIG_BF16 = 0xFF7F  # the most negative finite bfloat16: the additive mask of a key a query does not attend


def fp32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def scale_parts(scale: float) -> list:
    """The TRISC3 kernel's prescale on the FPU: scale (as a float32) = p1 + p2 + p3 exactly, each a bfloat16
    (returned as float32 bits): p1 the scale truncated to bfloat16, p2 the rest truncated, p3 what is left (at most 8
    significant bits). A bfloat16 query times each part is exact on the FPU in one fidelity phase.
    Any float is taken: a scale that is not finite gives [p1, 0, 0], so q x scale is +-inf or NaN as on the SFPU;
    a scale so small that its last parts fall in float32's subnormal range (|scale| < ~1e-33, where every score is ~0)
    keeps the truncated parts, within a relative 2^-16 of the scale."""

    def value(bits):
        return struct.unpack("<f", struct.pack("<I", bits))[0]

    s = fp32_bits(scale)
    p1 = s & 0xFFFF0000
    if not math.isfinite(value(s)):
        return [p1, 0, 0]
    r1 = value(s) - value(p1)  # exact: the float32's low mantissa bits
    p2 = fp32_bits(r1) & 0xFFFF0000
    r2 = r1 - value(p2)
    p3 = fp32_bits(r2) & 0xFFFF0000
    return [p1, p2, p3]


# The TRISC3 kernel: score tiles a semaphore hand-off between the threads covers, at most 7 groups a row.
T3_GROUPS_PER_ROW = 7


def t3_group(S_t: int) -> int:
    """Score tiles of a hand-off group (sub -> TRISC3, TRISC3 -> PV): at most T3_GROUPS_PER_ROW a row, so the two rows
    a thread can be ahead (two score rings) stay within a Tensix semaphore's maximum of 15 (the NEO's first row hands its
    first tile alone: one group more)."""
    return max(1, -(-S_t // T3_GROUPS_PER_ROW))


def validate_thread_plan(plan):
    r, kr, vr, c, w, k = (
        plan["reader"],
        plan["k_reader"],
        plan["v_reader"],
        plan["compute"],
        plan["writer"],
        plan["constants"],
    )
    if not (
        c in (1, 2, 4)
        and r == 1
        and kr == 1
        and vr == 1
        and w >= 1
        and k == 1
        and r + kr + vr + w + k <= FREE_DM_HARTS
        and c % w == 0
    ):
        # One reader a ring: each fills its ALL ring (the keys, the values) alone (one region per producer).
        raise ValueError(
            f"thread plan {plan}: need C in (1, 2, 4), one reader, one keys reader, one values reader, one constants "
            f"hart, W | C, R + 1 + 1 + W + 1 <= {FREE_DM_HARTS}"
        )


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Geometry:
    B: int
    Hq: int
    Hkv: int
    S_t: int
    D_t: int
    group: int
    P_in: int  # bytes of a tile of the input dtype
    P_acc: int  # bytes of a tile of the intermediate rings (scores, probabilities, statistics)


def geometry(q, k, fp32_dest_acc_en: bool) -> Geometry:
    B, Hq, S, D = (int(x) for x in q.shape)
    Hkv = int(k.shape[1])
    P_in = q.buffer_page_size()
    return Geometry(
        B=B,
        Hq=Hq,
        Hkv=Hkv,
        S_t=-(-S // TILE_HW),
        D_t=-(-D // TILE_HW),
        group=Hq // Hkv,
        P_in=P_in,
        P_acc=ttnn.tile_size(ttnn.float32 if fp32_dest_acc_en else ttnn.bfloat16),
    )


def dest_slots(fp32_dest_acc_en: bool) -> int:
    return DEST_SLOTS_FP32 if fp32_dest_acc_en else DEST_SLOTS_FP16


def qk_subblock_tiles(fp32_dest_acc_en: bool) -> int:
    """Score tiles of one QK DEST subblock: the whole section (the causal diagonal narrows its own subblock)."""
    return dest_slots(fp32_dest_acc_en)


def pv_subblock_tiles(fp32_dest_acc_en: bool) -> int:
    """Value columns of one PV DEST subblock: the section less the row-sum slot. Also the push quantum of
    cb_out_tiles, so its depth is counted in these."""
    return dest_slots(fp32_dest_acc_en) - 1


def out_depth_tiles(fp32_dest_acc_en: bool) -> int:
    """cb_out_tiles entries per NEO. The compute kernel gets it too: the last PV subblock of a row is narrower when
    pv_subblock_tiles does not divide D_t, so a push can reach the ring's end, and the kernel cuts such a push in two
    there (Quasar's pack does not wrap a reserved window)."""
    return OUT_DEPTH_SUBBLOCKS * pv_subblock_tiles(fp32_dest_acc_en)


# ---------------------------------------------------------------------------
# The deal: which rows every cluster and every NEO computes. The same closed form as kernels/sdpa_deal.hpp
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Deal:
    pair_rows: bool
    seg_units: int
    chunk_units: int
    chunks_per_seg: int
    total_chunks: int
    chunks_per_cluster: int  # m
    clusters_used: int
    segments: int

    def chunk(self, ci):
        """(segment, first unit, units) of chunk ci."""
        seg = ci // self.chunks_per_seg
        first = (ci % self.chunks_per_seg) * self.chunk_units
        return seg, first, min(self.chunk_units, self.seg_units - first)


def make_deal(g: Geometry, is_causal: bool, num_clusters: int, C: int) -> Deal:
    segments = g.B * g.Hkv
    rows_total = g.B * g.Hq * g.S_t
    pair_rows = bool(is_causal) and -(-rows_total // (num_clusters * C)) >= 2
    half = -(-g.S_t // 2)
    seg_units = g.group * half if pair_rows else g.group * g.S_t
    N = segments * seg_units
    u = -(-N // (num_clusters * C))
    chunk_units = min(C * u, C * -(-seg_units // C))
    chunks_per_seg = -(-seg_units // chunk_units)
    total_chunks = segments * chunks_per_seg
    m = -(-total_chunks // num_clusters)
    clusters_used = -(-total_chunks // m)
    return Deal(pair_rows, seg_units, chunk_units, chunks_per_seg, total_chunks, m, clusters_used, segments)


def rows_of_chunk(deal: Deal, n: int, C: int) -> int:
    """Rows every NEO computes in a chunk of n units (padded rounds included)."""
    per_neo_units = -(-n // C)
    return per_neo_units * (2 if deal.pair_rows else 1)


def t3_applies(g: Geometry, deal: Deal, C: int, fp32_dest_acc_en: bool) -> bool:
    """Whether a call takes the TRISC3 kernel (knob `exp_on_trisc3`). Polarity: if the call cannot have it, the
    other kernel; else TRISC3. Three predicates, each in the op's own terms:
    - benefit: a call whose NEOs each have one row of a chunk has no next row whose scores the math thread could
      compute while TRISC3 exponentiates, and the hand-off (S - m through L1 and a semaphore before the first
      exponential) is then in series with the row: such a call (Qwen3-VL's vision form, [1, 1, 128, 64]) is slower
      with TRISC3 than without. Two rows a NEO already gain.
    - feasibility: the TRISC3 kernel is built for one query tile-row a block (q_block_tiles = 1, what the op ships).
    - feasibility: its rings fit (they are larger than the other kernel's by one score row a NEO)."""
    return (
        rows_of_chunk(deal, deal.chunk_units, C) >= 2
        and q_block_tiles(g, C) == 1
        and not resident_misses(g, fp32_dest_acc_en, C, t3=True)
    )


# ---------------------------------------------------------------------------
# Regime `resident`: whether the rings of a call fit a cluster
# ---------------------------------------------------------------------------


def implicit_sync_fits(num_entries: int, producers: int, counters_per_producer: int) -> bool:
    """Whether tt-metal's implicit-sync descriptor accepts a ring side (dataflow_buffer.cpp,
    `dfb_txn_descriptor_violation` / `compute_optimal_txn_id_count`)."""
    for n in range(NUM_TXN_IDS, 0, -1):
        if num_entries % (n * producers * counters_per_producer) == 0 and num_entries // n <= MAX_TXN_BATCH:
            return True
    return False


def q_block_tiles(g: Geometry, C: int) -> int:
    """The block of query tile-rows: Q_BLOCK_TILES clamped by the ring cap of cb_scores."""
    return max(1, min(Q_BLOCK_TILES, DFB_RING_MAX_BYTES // (g.S_t * C * g.P_acc)))


def ring_entries(g: Geometry, C: int, fp32_dest_acc_en: bool, t3: bool = False) -> dict:
    """{ring: (entries, entry bytes)} of every ring of the program; t3: the TRISC3 kernel's rings."""
    qb = q_block_tiles(g, C)
    if t3:
        return {
            "cb_q_tiles": (Q_DEPTH_ROWS * qb * g.D_t * C, g.P_in),
            "cb_k_resident": (g.S_t * g.D_t, g.P_in),
            "cb_v_resident": (g.S_t * g.D_t, g.P_in),
            "cb_q_scaled": (qb * g.D_t * C, g.P_acc),
            # Two score rings, one row each, alternating by row: the math thread fills one (S, then S - m) while TRISC3
            # exponentiates the other in place and PV reads it. One ring of two rows would pass the ring cap at S_t 32.
            # No row-sum ring: PV makes a row-sum product per key tile.
            "cb_scores_0": (qb * g.S_t * C, g.P_acc),
            "cb_scores_1": (qb * g.S_t * C, g.P_acc),
            "cb_row_max": (qb * C, g.P_acc),
            "cb_out_tiles": (out_depth_tiles(fp32_dest_acc_en) * C, g.P_in),
            # The mask and, behind it, the identity: QK adds M x I into the diagonal's DEST slot on the FPU.
            "cb_causal_mask": (2, ttnn.tile_size(CONST_DTYPE)),
            "cb_ones": (1, ttnn.tile_size(CONST_DTYPE)),
            "cb_reduce_scaler": (1, ttnn.tile_size(CONST_DTYPE)),
            # The scale's three bfloat16 parts in rows 0-23, one tile a NEO, made by its own math thread.
            "cb_scale_parts": (C, ttnn.tile_size(CONST_DTYPE)),
        }
    return {
        "cb_q_tiles": (Q_DEPTH_ROWS * qb * g.D_t * C, g.P_in),
        "cb_k_resident": (g.S_t * g.D_t, g.P_in),
        "cb_v_resident": (g.S_t * g.D_t, g.P_in),
        "cb_q_scaled": (qb * g.D_t * C, g.P_acc),
        "cb_scores": (qb * g.S_t * C, g.P_acc),
        "cb_row_max": (qb * C, g.P_acc),
        # E = sum_j P[j] elementwise per row, accumulated by the packer in L1 during exp_block: PV makes one
        # row-sum product a row and subblock instead of one a key tile.
        "cb_row_sum_acc": (qb * C, g.P_acc),
        "cb_out_tiles": (out_depth_tiles(fp32_dest_acc_en) * C, g.P_in),
        "cb_causal_mask": (1, ttnn.tile_size(CONST_DTYPE)),
        "cb_ones": (1, ttnn.tile_size(CONST_DTYPE)),
        "cb_reduce_scaler": (1, ttnn.tile_size(CONST_DTYPE)),
    }


def budget() -> int:
    return ttnn.get_max_worker_l1_unreserved_size() - L1_RESERVE_BYTES


def resident_misses(g: Geometry, fp32_dest_acc_en: bool, C: int, t3: bool = False) -> list:
    """The predicates of `resident_fits` that fail for this call (empty: it fits), with the TRISC3 kernel's rings when
    t3."""
    rings = ring_entries(g, C, fp32_dest_acc_en, t3)
    misses = [
        f"{name} needs {n * size:,} B > {DFB_RING_MAX_BYTES:,} B"
        for name, (n, size) in rings.items()
        if n * size > DFB_RING_MAX_BYTES
    ]
    footprint = sum(n * size for n, size in rings.values())
    if footprint > budget():
        misses.append(f"the rings need {footprint:,} B of L1, the budget is {budget():,} B")
    # Implicit-sync sides: the readers produce Q (C counters) and K/V (ALL: one counter); the writer consumes O.
    W = THREAD_PLAN["writer"]
    for name, producers, counters in (
        ("cb_q_tiles", 1, C),
        ("cb_k_resident", 1, 1),
        ("cb_v_resident", 1, 1),
        ("cb_out_tiles", W, C // W),
    ):
        if not implicit_sync_fits(rings[name][0], producers, counters):
            misses.append(f"{name}: {rings[name][0]} entries do not form an implicit-sync batch")
    return misses


def resident_fits(g: Geometry, fp32_dest_acc_en: bool, C: int) -> bool:
    return not resident_misses(g, fp32_dest_acc_en, C)


SPLIT_NAMES = ("resident",)


def pick(q, k, fp32_dest_acc_en: bool, *, split=None) -> str:
    """The regime selection function: validate() and the program builder call it.

    `split` pins a regime; a pinned regime that cannot take the call raises ValueError with the failed predicate.
    Without a pin, a call no built regime takes is refused with NotImplementedError naming the deferred regime."""
    g = geometry(q, k, fp32_dest_acc_en)
    C = THREAD_PLAN["compute"]
    misses = resident_misses(g, fp32_dest_acc_en, C)
    if split is not None:
        if split not in SPLIT_NAMES:
            raise ValueError(f"scaled_dot_product_attention: no split {split!r}; the built splits are {SPLIT_NAMES}")
        if misses:
            raise ValueError(
                f"scaled_dot_product_attention: split 'resident' cannot take the call: {'; '.join(misses)}"
            )
        return split
    if misses:
        raise NotImplementedError(
            "scaled_dot_product_attention: the keys and values of a head do not stay resident on one cluster "
            f"({'; '.join(misses)}); this needs the deferred kv-chunked regime"
        )
    return "resident"


# ---------------------------------------------------------------------------
# The program
# ---------------------------------------------------------------------------


def clusters_row_major(grid, count):
    """The first `count` clusters of the grid, row-major."""
    return [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(count)]


def core_range_set(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _dm_config(make, explicit_rings):
    hw = make()
    if explicit_rings:
        hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(disable_dfb_implicit_sync_for=explicit_rings)
    return hw


def plan_call(q, k, is_causal: bool, fp32_dest_acc_en: bool, grid=None):
    """Everything the program builder derives from a call: geometry, deal, grid, knobs."""
    plan = THREAD_PLAN
    validate_thread_plan(plan)
    C = plan["compute"]
    g = geometry(q, k, fp32_dest_acc_en)
    if grid is None:
        grid = (
            ttnn.CoreCoord(*GRID_OVERRIDE) if GRID_OVERRIDE is not None else q.device().compute_with_storage_grid_size()
        )
    num_clusters = grid.x * grid.y
    deal = make_deal(g, is_causal, num_clusters, C)
    knobs = {
        "q_block_tiles": q_block_tiles(g, C),
        "kv_block_tiles": g.S_t,  # the whole key axis, resident (regime `resident`)
        "d_block_tiles": g.D_t,
        "dest_slots": dest_slots(fp32_dest_acc_en),
        "qk_subblock_tiles": qk_subblock_tiles(fp32_dest_acc_en),
        "pv_subblock_tiles": pv_subblock_tiles(fp32_dest_acc_en),
        "q_depth_rows": Q_DEPTH_ROWS,
        "out_depth_tiles": out_depth_tiles(fp32_dest_acc_en),
    }
    # Which thread exponentiates: 1, TRISC3 through the SrcS pipeline, overlapping the math thread's FPU work
    # (kernels/scaled_dot_product_attention_compute_t3.cpp); 0, the math thread in DEST (the other kernel). With it, the
    # score tiles of one hand-off group between the threads.
    t3 = t3_applies(g, deal, C, fp32_dest_acc_en)
    knobs["exp_on_trisc3"] = int(t3)
    knobs["t3_group"] = t3_group(g.S_t) if t3 else 0
    return g, deal, grid, knobs


def q_scaled_narrow(q, scale: float, fp32_dest_acc_en: bool) -> bool:
    """Whether cb_q_scaled holds q * scale in the queries' bfloat16 instead of the accumulator's float32: when that
    product is exact in bfloat16, i.e. a bfloat16 query times a power of two (only the exponent moves). The ring then
    holds the very values the float32 ring would, in half the bytes: the prescale packs half as much and each of a
    row's QK unpacks of Q reads half as much. Under a 16-bit DEST the ring is bfloat16 already."""
    if not fp32_dest_acc_en or q.dtype != ttnn.bfloat16:
        return False
    mantissa, _ = math.frexp(float(scale))
    return abs(mantissa) == 0.5


def create_program_artifacts(q, k, v, out, *, is_causal: bool, scale: float, compute_config, split=None):
    fp32_dest = bool(compute_config.fp32_dest_acc_en)
    pick(q, k, fp32_dest, split=split)  # the one selection function; `resident` is the only built regime
    plan = THREAD_PLAN
    R, C, W = plan["reader"], plan["compute"], plan["writer"]
    g, deal, grid, knobs = plan_call(q, k, is_causal, fp32_dest)
    t3 = bool(knobs["exp_on_trisc3"])  # the TRISC3 kernel (t3_applies)

    cores = clusters_row_major(grid, deal.clusters_used)
    core_set = core_range_set(cores)
    m = deal.chunks_per_cluster
    first_chunk = {c: i * m for i, c in enumerate(cores)}
    num_chunks = {c: min(deal.total_chunks, (i + 1) * m) - i * m for i, c in enumerate(cores)}

    acc_dtype = ttnn.float32 if fp32_dest else ttnn.bfloat16
    q_narrow = q_scaled_narrow(q, scale, fp32_dest)  # cb_q_scaled in the queries' bfloat16 (exact)
    ring_dtype = {
        "cb_q_tiles": q.dtype,
        "cb_k_resident": k.dtype,
        "cb_v_resident": v.dtype,
        "cb_q_scaled": q.dtype if q_narrow else acc_dtype,
        "cb_scores": acc_dtype,
        "cb_scores_0": acc_dtype,
        "cb_scores_1": acc_dtype,
        "cb_row_max": acc_dtype,
        "cb_row_sum_acc": acc_dtype,
        "cb_out_tiles": out.dtype,
        "cb_causal_mask": CONST_DTYPE,
        "cb_ones": CONST_DTYPE,
        "cb_reduce_scaler": CONST_DTYPE,
        "cb_scale_parts": CONST_DTYPE,
    }
    dfbs = [
        # ring_entries sizes cb_q_scaled at the accumulator's page for resident_fits (conservative); a narrow ring
        # takes the queries' page.
        E.DataflowBufferSpec(
            unique_id=name,
            entry_size=g.P_in if (q_narrow and name == "cb_q_scaled") else size,
            num_entries=n,
            data_format_metadata=ring_dtype[name],
        )
        for name, (n, size) in ring_entries(g, C, fp32_dest, t3).items()
    ]
    tensor_parameters = [
        E.TensorParameter(unique_id=n, spec=t.spec) for n, t in (("q", q), ("k", k), ("v", v), ("out", out))
    ]

    # The deal and the geometry: the same compile-time arguments for every kernel (kernels/sdpa_deal.hpp).
    deal_args = {
        "compute_threads": C,
        "S_t": g.S_t,
        "D_t": g.D_t,
        "Hq": g.Hq,
        "Hkv": g.Hkv,
        "group": g.group,
        "pair_rows": int(deal.pair_rows),
        "is_causal": int(bool(is_causal)),
        "seg_units": deal.seg_units,
        "chunk_units": deal.chunk_units,
        "chunks_per_seg": deal.chunks_per_seg,
        "q_block_tiles": knobs["q_block_tiles"],
    }
    chunk_schema = E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["first_chunk", "num_chunks"])
    chunk_args = {"first_chunk": first_chunk, "num_chunks": num_chunks}

    reader = E.KernelSpec(
        unique_id="reader",
        source=str(KERNEL_DIR / "scaled_dot_product_attention_reader.cpp"),
        hw_config=_dm_config(E.create_reader_datamovement_config, []),
        num_threads=R,
        dfb_bindings=[E.producer_of("cb_q_tiles", "cb_q_tiles")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="q", accessor_name="q")],
        compile_time_args={**deal_args, "reader_threads": R},
        runtime_arg_schema=chunk_schema,
    )
    # The keys on a hart of their own: K is its first read, and a cluster's first row waits for nothing else it reads.
    k_reader = E.KernelSpec(
        unique_id="k_reader",
        source=str(KERNEL_DIR / "scaled_dot_product_attention_k_reader.cpp"),
        hw_config=_dm_config(E.create_reader_datamovement_config, []),
        num_threads=plan["k_reader"],
        dfb_bindings=[E.producer_of("cb_k_resident", "cb_k_resident")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="k", accessor_name="k")],
        compile_time_args={**deal_args, "k_reader_threads": plan["k_reader"]},
        runtime_arg_schema=chunk_schema,
    )
    # The values on a hart of their own: on the queries' hart they would go in front of every NEO's second row's Q.
    v_reader = E.KernelSpec(
        unique_id="v_reader",
        source=str(KERNEL_DIR / "scaled_dot_product_attention_v_reader.cpp"),
        hw_config=_dm_config(E.create_reader_datamovement_config, []),
        num_threads=plan["v_reader"],
        dfb_bindings=[E.producer_of("cb_v_resident", "cb_v_resident")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="v", accessor_name="v")],
        compile_time_args={**deal_args, "v_reader_threads": plan["v_reader"]},
        runtime_arg_schema=chunk_schema,
    )
    constants_rings = ["cb_causal_mask", "cb_ones", "cb_reduce_scaler"]
    constants = E.KernelSpec(
        unique_id="constants",
        source=str(KERNEL_DIR / "scaled_dot_product_attention_constants.cpp"),
        hw_config=_dm_config(E.create_reader_datamovement_config, constants_rings),
        num_threads=plan["constants"],
        dfb_bindings=[E.producer_of(n, n) for n in constants_rings],
        compile_time_args={
            "neg_big": NEG_BIG_BF16,
            "is_causal": int(bool(is_causal)),
            "mask_entries": 2 if t3 else 1,
        },  # the TRISC3 kernel's FPU mask reads the identity
    )
    approx = bool(compute_config.math_approx_mode)
    acc_rings = (
        ("cb_q_scaled", "cb_scores_0", "cb_scores_1", "cb_row_max")
        if t3
        else ("cb_q_scaled", "cb_scores", "cb_row_max", "cb_row_sum_acc")
    )
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(
            KERNEL_DIR
            / ("scaled_dot_product_attention_compute_t3.cpp" if t3 else "scaled_dot_product_attention_compute.cpp")
        ),
        hw_config=E.ComputeHardwareConfig(
            fpu_math_fidelity=compute_config.math_fidelity,  # always explicit (ttsim aborts without it)
            sfpu_precision_mode=E.Precision.Approximate if approx else E.Precision.Precise,
            enable_32_bit_dest=fp32_dest,
            # The float32 rings the kernel consumes go through the source registers (default unpack).
            # (a bfloat16 cb_q_scaled takes the default unpack of the bfloat16 rings)
            unpack_modes={
                name: E.UnpackMode.UnpackToSrc for name in acc_rings if not (q_narrow and name == "cb_q_scaled")
            }
            if fp32_dest
            else {},
        ),
        num_threads=C,
        dfb_bindings=[
            E.consumer_of("cb_q_tiles", "cb_q_tiles"),
            E.all_consumer_of("cb_k_resident", "cb_k_resident"),
            E.all_consumer_of("cb_v_resident", "cb_v_resident"),
            E.all_consumer_of("cb_causal_mask", "cb_causal_mask"),
            E.all_consumer_of("cb_ones", "cb_ones"),
            E.all_consumer_of("cb_reduce_scaler", "cb_reduce_scaler"),
            *[b for name in acc_rings for b in (E.producer_of(name, name), E.consumer_of(name, name))],
            *(
                [E.producer_of("cb_scale_parts", "cb_scale_parts"), E.consumer_of("cb_scale_parts", "cb_scale_parts")]
                if t3
                else []
            ),
            E.producer_of("cb_out_tiles", "cb_out_tiles"),
        ],
        compile_time_args={
            **deal_args,
            "kv_block_tiles": knobs["kv_block_tiles"],
            "dest_slots": knobs["dest_slots"],
            "qk_subblock_tiles": knobs["qk_subblock_tiles"],
            "pv_subblock_tiles": knobs["pv_subblock_tiles"],
            "out_depth_tiles": knobs["out_depth_tiles"],
            "exp_approx": int(approx),
            **({"t3_group": knobs["t3_group"]} if t3 else {}),
        },
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["first_chunk", "num_chunks"],
            common_runtime_arg_names=["scale_bits"] + (["scale_p1", "scale_p2", "scale_p3"] if t3 else []),
        ),
    )
    writer = E.KernelSpec(
        unique_id="writer",
        source=str(KERNEL_DIR / "scaled_dot_product_attention_writer.cpp"),
        hw_config=_dm_config(E.create_writer_datamovement_config, []),
        num_threads=W,
        dfb_bindings=[E.consumer_of("cb_out_tiles", "cb_out_tiles")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="out", accessor_name="out")],
        compile_time_args={**deal_args, "writer_threads": W},
        runtime_arg_schema=chunk_schema,
    )
    kernels = [reader, k_reader, v_reader, constants, compute, writer]
    spec = E.ProgramSpec(
        name="scaled_dot_product_attention",
        kernels=kernels,
        dataflow_buffers=dfbs,
        tensor_parameters=tensor_parameters,
        work_units=[E.WorkUnitSpec(name="main", kernels=[kk.unique_id for kk in kernels], target_nodes=core_set)],
    )
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel="reader", runtime_arg_values=chunk_args),
            E.KernelRunArgs(kernel="k_reader", runtime_arg_values=chunk_args),
            E.KernelRunArgs(kernel="v_reader", runtime_arg_values=chunk_args),
            E.KernelRunArgs(kernel="constants"),
            E.KernelRunArgs(
                kernel="compute",
                runtime_arg_values=chunk_args,
                common_runtime_arg_values={
                    "scale_bits": fp32_bits(scale),
                    **(dict(zip(("scale_p1", "scale_p2", "scale_p3"), scale_parts(scale))) if t3 else {}),
                },
            ),
            E.KernelRunArgs(kernel="writer", runtime_arg_values=chunk_args),
        ]
    )
    return spec, run_args, {"q": 0, "k": 1, "v": 2, "out": 3}
