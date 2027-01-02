# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Shared wide nullable schema for Quasar performance reports (v1).

Separate published table from the WH/BH schema in ``wide_schema.py``. A Quasar
run is aligned to this schema; a WH/BH run is aligned to that one. The two must
not be mixed: Quasar-only columns (face dims, unpacker engine, ...) stay out of
the WH/BH table, and WH/BH-only columns stay out of this one.

Same conventions as ``wide_schema``: one row per test config per run; every
column except ``marker`` and the mandatory provenance keys is nullable; Column
dtype/nullability/origin are the contract the Parquet writer enforces.

Imports no device libraries, so it loads without hardware.
"""

from tt_llk_perf import metrics as _mc

from .schema import (
    MEAN,
    METRIC_BASES,
    RUN_TYPE_NAMES,
    STD,
    metric_column,
    stat_column,
)
from .wide_schema import Column

# Same PerfRunType timing grid as WH/BH, plus the 4-TRISC parallel FPU/SFPU
# bases (#53072): L1_TO_L1[FPU], L1_TO_L1[SFPU], SFPU_ISOLATE.
_TIMING_BASES = (
    "L1_TO_L1",
    "L1_TO_L1[FPU]",
    "L1_TO_L1[SFPU]",
    "UNPACK_ISOLATE",
    "MATH_ISOLATE",
    "PACK_ISOLATE",
    "SFPU_ISOLATE",
)
_TIMING_COLUMNS = [
    Column(stat_column(base, kind), "float64", True, "timing")
    for base in _TIMING_BASES
    for kind in (MEAN, STD)
]


# ── The published Quasar table: headers + provenance ─────────────────────────
DB_SCHEMA = [
    Column("marker", "string", False, "identity"),
    # formats
    Column("formats.input_A", "string", True, "formats"),
    Column("formats.input_B", "string", True, "formats"),
    Column("formats.output", "string", True, "formats"),
    Column("formats.register_A", "string", True, "formats"),
    Column("formats.register_B", "string", True, "formats"),
    Column("formats.sfpu_src", "string", True, "formats"),
    Column("formats.sfpu_dst", "string", True, "formats"),
    # flags
    Column("dest_acc", "string", True, "flags"),
    Column("speed_of_light", "bool", True, "flags"),
    Column("accounting_version", "int64", True, "flags"),
    Column("unpack_to_dest", "string", True, "flags"),
    # key
    Column("loop_factor", "int64", True, "key"),
    # tile_cnt counts tiles, not calls. perf_pack_quasar (pack_quasar_test.cpp) packs and unpacks a block per
    # _llk_pack_ / _llk_unpack_unary_operand_ call, while WH/BH perf_pack and the other Quasar perf kernels issue
    # one call per tile, so per-call overhead is spread over a block in perf_pack_quasar rows. Stored cycles are
    # raw loop totals; the per-tile divisor is loop_factor * tile_cnt.
    Column("tile_cnt", "int64", True, "key"),
    # configuration — Quasar test parameters + pipeline-injected dims
    Column("acc_to_dest", "bool", True, "configuration"),
    Column("alpha_bits", "int64", True, "configuration"),
    Column("approx_mode", "string", True, "configuration"),
    Column("bcast_reinit_per_block", "bool", True, "configuration"),
    Column("beta_bits", "int64", True, "configuration"),
    Column("binop_mathop", "string", True, "configuration"),
    Column("blaze_compat", "bool", True, "configuration"),
    Column("block_ct_dim", "int64", True, "configuration"),
    Column("block_rt_dim", "int64", True, "configuration"),
    Column("broadcast_type", "string", True, "configuration"),
    Column("c_dimm", "int64", True, "configuration"),
    Column("chunk_base", "int64", True, "configuration"),
    Column("chunk_base_mode", "string", True, "configuration"),
    Column("copy_block", "bool", True, "configuration"),
    Column("core_id", "int64", True, "configuration"),
    Column("data_copy_type", "string", True, "configuration"),
    Column("dense_tiles", "bool", True, "configuration"),
    Column("dest_sync", "string", True, "configuration"),
    Column("dst_index", "int64", True, "configuration"),
    Column("dst_rounding", "string", True, "configuration"),
    Column("dst_tile_idx", "int64", True, "configuration"),
    Column("enable_2x_format", "bool", True, "configuration"),
    Column("enable_direct_indexing", "bool", True, "configuration"),
    Column("face_c_dim", "int64", True, "configuration"),
    Column("face_r_dim", "int64", True, "configuration"),
    Column("first_chunk", "int64", True, "configuration"),
    Column("full_ct_dim", "int64", True, "configuration"),
    Column("full_rt_dim", "int64", True, "configuration"),
    Column("fused_e2e", "bool", True, "configuration"),
    Column("fused_reduce", "bool", True, "configuration"),
    Column("group_id", "int64", True, "configuration"),
    Column("group_kt_dim", "int64", True, "configuration"),
    Column("group_shift", "int64", True, "configuration"),
    Column("in0_face_c_dim", "int64", True, "configuration"),
    Column("in0_face_r_dim", "int64", True, "configuration"),
    Column("in1_face_c_dim", "int64", True, "configuration"),
    Column("in1_face_r_dim", "int64", True, "configuration"),
    Column("index_op", "string", True, "configuration"),
    Column("input_format", "string", True, "configuration"),
    Column("input_num_blocks", "int64", True, "configuration"),
    Column("input_num_tiles_in_block", "int64", True, "configuration"),
    Column("is_reduce_to_one", "bool", True, "configuration"),
    Column("k", "int64", True, "configuration"),
    Column("k_dimm", "int64", True, "configuration"),
    Column("l1_acc", "string", True, "configuration"),
    Column("l1_acc_dst", "string", True, "configuration"),
    Column("lsb_row_major", "bool", True, "configuration"),
    Column("math_fidelity", "string", True, "configuration"),
    Column("math_transpose_faces", "string", True, "configuration"),
    Column("mathop", "string", True, "configuration"),
    Column("matmul_tile_mode", "bool", True, "configuration"),
    Column("narrow_row", "bool", True, "configuration"),
    Column("num_blocks", "int64", True, "configuration"),
    Column("num_chunks", "int64", True, "configuration"),
    Column("num_faces", "int64", True, "configuration"),
    Column("num_faces_A", "int64", True, "configuration"),
    Column("num_faces_B", "int64", True, "configuration"),
    Column("num_faces_c_dim_A", "int64", True, "configuration"),
    Column("num_faces_c_dim_B", "int64", True, "configuration"),
    Column("num_faces_r_dim_A", "int64", True, "configuration"),
    Column("num_faces_r_dim_B", "int64", True, "configuration"),
    Column("num_rows", "int64", True, "configuration"),
    Column("num_tiles_in_block", "int64", True, "configuration"),
    Column("out_tile", "int64", True, "configuration"),
    Column("output_format", "string", True, "configuration"),
    Column("output_num_blocks", "int64", True, "configuration"),
    Column("output_num_tiles_in_block", "int64", True, "configuration"),
    Column("output_tile_cnt", "int64", True, "configuration"),
    Column("overlapped_workload", "bool", True, "configuration"),
    Column("pool_type", "string", True, "configuration"),
    Column("quasar_variant", "string", True, "configuration"),
    Column("r_dimm", "int64", True, "configuration"),
    Column("reduce_block_ct_dim", "int64", True, "configuration"),
    Column("reduce_reinit_per_block", "bool", True, "configuration"),
    Column("reduce_rows_per_dest", "int64", True, "configuration"),
    Column("reinit_after_copy", "bool", True, "configuration"),
    Column("relu_config", "int64", True, "configuration"),
    Column("relu_type", "string", True, "configuration"),
    Column("reuse_dest_type", "string", True, "configuration"),
    Column("seg_base", "int64", True, "configuration"),
    Column("sfpu_bcast_dim", "string", True, "configuration"),
    Column("sfpu_impl", "string", True, "configuration"),
    Column("sign_magnitude", "bool", True, "configuration"),
    Column("sort_direction", "string", True, "configuration"),
    Column("sort_mode", "string", True, "configuration"),
    Column("src0_tile_idx", "int64", True, "configuration"),
    Column("src1_tile_idx", "int64", True, "configuration"),
    Column("tail_elements", "int64", True, "configuration"),
    Column("ternary_scalar_bits", "int64", True, "configuration"),
    # TopK (perf_topk_quasar): K and the matrix width drive the merge pipeline. The rest are
    # columns here because TOPK emits them for every test that uses it; the Quasar kernel reads
    # only topk_k, topk_matrix_width, topk_sort_direction and topk_stable_sort, so on Quasar the
    # others carry the TOPK defaults.
    Column("topk_fused_stable", "bool", True, "configuration"),
    Column("topk_k", "int64", True, "configuration"),
    Column("topk_matrix_width", "int64", True, "configuration"),
    Column("topk_merge_m_iter", "int64", True, "configuration"),
    Column("topk_merge_only", "bool", True, "configuration"),
    Column("topk_rank_stamped", "bool", True, "configuration"),
    Column("topk_sort_direction", "string", True, "configuration"),
    Column("topk_split_phase", "int64", True, "configuration"),
    Column("topk_split_phase2", "int64", True, "configuration"),
    Column("topk_split_reinit", "bool", True, "configuration"),
    Column("topk_stable_sort", "bool", True, "configuration"),
    Column("topk_tag_bits", "int64", True, "configuration"),
    Column("topk_xl_move_segment", "bool", True, "configuration"),
    Column("topk_xl_presorted", "bool", True, "configuration"),
    Column("unpack_transpose_faces", "string", True, "configuration"),
    Column("unpack_transpose_within_face", "string", True, "configuration"),
    Column("unpacker_engine_sel", "string", True, "configuration"),
    Column("value_bits", "int64", True, "configuration"),
    Column("vector_mode", "string", True, "configuration"),
    Column("zero_point_bits", "int64", True, "configuration"),
    # timing (complete {mean, std} x base grid — see _TIMING_COLUMNS above)
    *_TIMING_COLUMNS,
    # ── provenance: stamped by the publish layer, never emitted by a test ──
    Column("test_name", "string", False, "identity", origin="ci"),
    Column("commit_sha", "string", False, "provenance", origin="ci"),
    Column("arch", "string", False, "provenance", origin="ci"),
    Column("run_id", "string", False, "provenance", origin="ci"),
    Column("timestamp", "string", False, "provenance", origin="ci"),
    # PR | nightly | baseline
    Column("pipeline", "string", False, "provenance", origin="ci"),
    Column(
        "pr_number", "string", True, "provenance", origin="ci"
    ),  # NULL for nightly and baseline runs
    # What executed the run: emulator | simulator | silicon, and its build.
    # Quasar numbers from different platforms must never share a trend. The
    # warehouse keeps both on RUNS (optional there, so WH/BH need not send them).
    Column("platform", "string", True, "provenance", origin="ci"),
    Column("platform_version", "string", True, "provenance", origin="ci"),
]

OUTPUT_SCHEMA = [c for c in DB_SCHEMA if c.origin == "test"]
PROVENANCE = [c for c in DB_SCHEMA if c.origin == "ci"]
MANDATORY = [c.name for c in DB_SCHEMA if not c.nullable]

# Columns a Quasar test emits but the published table intentionally drops.
# TEXT_SIZE(...) is per-stage ELF code size; not used by the gate. SFPU_ISOLATE
# is 4-TRISC-only (#53072) and must not live on the WH/BH dropped set.
_L1_CLIENT_METRIC_KEYS = tuple(
    _mc.l1_client_metric_key(_mc.quasar_l1_client_label(sel))
    for sel in range(_mc.QUASAR_L1_CLIENT_NUM_SUBPORTS * 8)
    if _mc.quasar_l1_client_selection_is_valid(sel)
)

DROPPED_COLUMNS = (
    {
        "TEXT_SIZE(L1_TO_L1)",
        "TEXT_SIZE(MATH_ISOLATE)",
        "TEXT_SIZE(PACK_ISOLATE)",
        "TEXT_SIZE(UNPACK_ISOLATE)",
        "TEXT_SIZE(SFPU_ISOLATE)",
    }
    | {
        metric_column(run_type, base)
        for run_type in RUN_TYPE_NAMES
        for metric in METRIC_BASES
        for base in (metric, stat_column(metric, MEAN), stat_column(metric, STD))
    }
    | {
        # One column per l1_client selection that can carry data; like the other metrics, CSV only.
        metric_column(run_type, base)
        for run_type in RUN_TYPE_NAMES
        for metric in _L1_CLIENT_METRIC_KEYS
        for base in (metric, stat_column(metric, MEAN), stat_column(metric, STD))
    }
)
