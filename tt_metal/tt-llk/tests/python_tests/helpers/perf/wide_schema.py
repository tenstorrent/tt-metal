# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Shared wide nullable schema for LLK performance reports (v1).

DB_SCHEMA is the one published table: every column, and the exact schema the
Parquet is written with and handed to the data team. Each column declares its
``origin`` — ``"test"`` (a perf test emits it) or ``"ci"`` (the publish layer
stamps it). Two views derive from that single source of truth:

  OUTPUT_SCHEMA  the origin=="test" columns — what a report is validated against.
  PROVENANCE     the origin=="ci" columns — run context (commit, arch, run id, ...).

One row per test config per run. Every column except ``marker`` and the mandatory
provenance keys is nullable: a test fills the columns it uses, the rest stay NULL.
New columns are added later as nullable, so v1 need not be complete.

Imports no device libraries, so it loads without hardware.
"""

from dataclasses import dataclass

from .schema import (
    MEAN,
    METRIC_BASES,
    RUN_TYPE_NAMES,
    STD,
    metric_column,
    stat_column,
)


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str  # int64 | float64 | bool | string
    nullable: bool
    category: str
    origin: str = "test"  # who fills the column: "test" | "ci"


# Timing columns are formula-driven: mean(<base>) for every run type, std(<base>)
# once a run type runs >=2 iterations. Enumerate the full {mean, std} x base grid
# so the schema is a superset of any run config, not just what one nightly sampled.
_TIMING_BASES = (
    "L1_TO_L1",
    "UNPACK_ISOLATE",
    "MATH_ISOLATE",
    "PACK_ISOLATE",
)
_TIMING_COLUMNS = [
    Column(stat_column(base, kind), "float64", True, "timing")
    for base in _TIMING_BASES
    for kind in (MEAN, STD)
]


# ── The one published table: every column, headers + provenance ─────────────
# This IS the table handed to the data team; the Parquet is written with it. Each
# column's `origin` says who fills it — "test" (default) or "ci".
# Counter metrics are deliberately not here, see DROPPED_COLUMNS below. Quasar has
# its own published table in wide_schema_quasar.py — do not mix Quasar columns in.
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
    Column("sdpa_op", "string", True, "configuration"),
    Column("softplus_beta_bits", "int64", True, "configuration"),
    Column("softplus_beta_reciprocal_bits", "int64", True, "configuration"),
    Column("softplus_threshold_bits", "int64", True, "configuration"),
    Column("speed_of_light", "bool", True, "flags"),
    Column("unpack_to_dest", "string", True, "flags"),
    # key
    Column("loop_factor", "int64", True, "key"),
    # tile_cnt counts tiles, not calls. perf_pack_quasar (pack_quasar_test.cpp) packs and unpacks a block per
    # _llk_pack_ / _llk_unpack_unary_operand_ call, while WH/BH perf_pack and the other Quasar perf kernels issue
    # one call per tile, so per-call overhead is spread over a block in perf_pack_quasar rows. Stored cycles are
    # raw loop totals; the per-tile divisor is loop_factor * tile_cnt.
    Column("tile_cnt", "int64", True, "key"),
    # configuration
    Column("acc_to_dest", "bool", True, "configuration"),
    Column("alpha_bits", "int64", True, "configuration"),
    Column("approx_mode", "string", True, "configuration"),
    Column("bcast_compensated", "bool", True, "configuration"),
    Column("bcast_preserve", "bool", True, "configuration"),
    Column("bcast_reinit_per_block", "bool", True, "configuration"),
    Column("bcast_clobber_unpa_x_end", "bool", True, "configuration"),
    Column("bcast_dest_reuse_num_faces", "int64", True, "configuration"),
    Column("bcast_dest_reuse_num_tiles", "int64", True, "configuration"),
    Column("bcast_dest_reuse_type", "string", True, "configuration"),
    Column("bcast_preserve_src_zero_flag", "bool", True, "configuration"),
    Column("beta_bits", "int64", True, "configuration"),
    Column("binary_init_before_ema", "bool", True, "configuration"),
    Column("binop_mathop", "string", True, "configuration"),
    Column("block_ct_dim", "int64", True, "configuration"),
    Column("block_rt_dim", "int64", True, "configuration"),
    Column("broadcast_type", "string", True, "configuration"),
    Column("calls", "int64", True, "configuration"),
    Column("c_dimm", "int64", True, "configuration"),
    Column("clamp_negative", "bool", True, "configuration"),
    Column("clamped_silu_op", "string", True, "configuration"),
    Column("clamped_silu_scalar0", "float64", True, "configuration"),
    Column("clamped_silu_scalar1", "float64", True, "configuration"),
    Column("clear_dest", "bool", True, "configuration"),
    Column("clobber_lregs", "bool", True, "configuration"),
    Column("clobber_op", "int64", True, "configuration"),
    Column("configure_remap", "bool", True, "configuration"),
    Column("ct_dim", "int64", True, "configuration"),
    Column("csa_row_offset", "int64", True, "configuration"),
    Column("data_copy_type", "string", True, "configuration"),
    Column("datum_bytes", "int64", True, "configuration"),
    Column("dest_sync", "string", True, "configuration"),
    Column("enable_direct_indexing", "bool", True, "configuration"),
    Column("exact_col_bcast", "bool", True, "configuration"),
    Column("dst_index", "int64", True, "configuration"),
    Column("dst_rounding", "string", True, "configuration"),
    Column("early_poll", "bool", True, "configuration"),
    Column("face_c_dim", "int64", True, "configuration"),
    Column("face_r_dim", "int64", True, "configuration"),
    Column("fast_interpolate", "bool", True, "configuration"),
    Column("fast_mode", "string", True, "configuration"),
    Column("form_hoist", "int64", True, "configuration"),
    Column("form_kind", "int64", True, "configuration"),
    Column("full_ct_dim", "int64", True, "configuration"),
    Column("full_rt_dim", "int64", True, "configuration"),
    Column("fused_sort", "string", True, "configuration"),
    Column("in0_c_dim", "int64", True, "configuration"),
    Column("in0_face_c_dim", "int64", True, "configuration"),
    Column("in0_face_r_dim", "int64", True, "configuration"),
    Column("in0_r_dim", "int64", True, "configuration"),
    Column("in1_c_dim", "int64", True, "configuration"),
    Column("in1_face_c_dim", "int64", True, "configuration"),
    Column("in1_face_r_dim", "int64", True, "configuration"),
    Column("in1_r_dim", "int64", True, "configuration"),
    Column("in1_read_transposed", "bool", True, "configuration"),
    Column("inject_denormal", "int64", True, "configuration"),
    Column("inject_negative_zero", "int64", True, "configuration"),
    Column("input_format", "string", True, "configuration"),
    Column("input_num_blocks", "int64", True, "configuration"),
    Column("input_num_tiles_in_block", "int64", True, "configuration"),
    Column("is_reduce_to_one", "bool", True, "configuration"),
    Column("iterations", "int64", True, "configuration"),
    Column("k_dimm", "int64", True, "configuration"),
    Column("l1_acc", "string", True, "configuration"),
    Column("l1_acc_dst", "string", True, "configuration"),
    Column("math_fidelity", "string", True, "configuration"),
    Column("math_risc_ack", "bool", True, "configuration"),
    Column("math_transpose_faces", "string", True, "configuration"),
    Column("mathop", "string", True, "configuration"),
    Column("matmul_l1_acc", "string", True, "configuration"),
    Column("matmul_nb", "int64", True, "configuration"),
    Column("mm_transpose", "bool", True, "configuration"),
    Column("num_blocks", "int64", True, "configuration"),
    Column("num_faces", "int64", True, "configuration"),
    Column("num_faces_A", "int64", True, "configuration"),
    Column("num_faces_B", "int64", True, "configuration"),
    Column("num_faces_c_dim_A", "int64", True, "configuration"),
    Column("num_faces_c_dim_B", "int64", True, "configuration"),
    Column("num_faces_r_dim_A", "int64", True, "configuration"),
    Column("num_faces_r_dim_B", "int64", True, "configuration"),
    Column("num_guard_tiles", "int64", True, "configuration"),
    Column("num_rows_to_pack", "int64", True, "configuration"),
    Column("num_tiles_in_block", "int64", True, "configuration"),
    Column("tile_dst_ct_offset", "int64", True, "configuration"),
    Column("out_of_place", "int64", True, "configuration"),
    Column("out_zero_point_bits", "int64", True, "configuration"),
    Column("output_format", "string", True, "configuration"),
    Column("output_num_blocks", "int64", True, "configuration"),
    Column("output_num_tiles_in_block", "int64", True, "configuration"),
    Column("output_tile_cnt", "int64", True, "configuration"),
    Column("overlap_first_half", "bool", True, "configuration"),
    Column("pack_block", "string", True, "configuration"),
    Column("pack_block_alt", "string", True, "configuration"),
    Column("api_arm", "string", True, "configuration"),
    Column("api_tiles", "int64", True, "configuration"),
    Column("api_kt", "int64", True, "configuration"),
    Column("api_out", "int64", True, "configuration"),
    Column("api_matmul", "bool", True, "configuration"),
    Column("api_sfpu", "bool", True, "configuration"),
    Column("api_dst", "int64", True, "configuration"),
    Column("api_partial_face", "bool", True, "configuration"),
    Column("api_num_faces", "int64", True, "configuration"),
    Column("pack_block_method", "string", True, "configuration"),
    Column("pack_reconfig", "string", True, "configuration"),
    Column("pack_k", "int64", True, "configuration"),
    Column("pack_untilize_benchmark", "string", True, "configuration"),
    Column("partial_a", "bool", True, "configuration"),
    Column("partial_b", "bool", True, "configuration"),
    Column("partial_face_math", "bool", True, "configuration"),
    Column("partial_face_pack", "bool", True, "configuration"),
    Column("per_tile_reconfig", "bool", True, "configuration"),
    Column("pool_type", "string", True, "configuration"),
    Column("preserve_src_zero_flag", "bool", True, "configuration"),
    Column("r_dimm", "int64", True, "configuration"),
    Column("read_transposed", "bool", True, "configuration"),
    Column("reduce_block_ct_dim", "int64", True, "configuration"),
    Column("reduce_pool", "string", True, "configuration"),
    Column("reduce_rows_per_dest", "int64", True, "configuration"),
    Column("reinit_mode", "int64", True, "configuration"),
    Column("reinit_per_row", "bool", True, "configuration"),
    Column("reinit_per_tile", "bool", True, "configuration"),
    Column("relu_config", "int64", True, "configuration"),
    Column("relu_type", "string", True, "configuration"),
    Column("respect_trigger", "bool", True, "configuration"),
    Column("reuse_dest_type", "string", True, "configuration"),
    Column("row_mop", "bool", True, "configuration"),
    Column("one_stall_end", "bool", True, "configuration"),
    Column("row_elements", "int64", True, "configuration"),
    Column("sampling_op", "string", True, "configuration"),
    Column("scale_bf16", "int64", True, "configuration"),
    Column("scale_en", "bool", True, "configuration"),
    Column("sdpa_bcast_dense", "bool", True, "configuration"),
    Column("sdpa_bcast_num_tiles", "int64", True, "configuration"),
    Column("sdpa_fw_op", "string", True, "configuration"),
    Column("sdpa_input_tile_offset", "int64", True, "configuration"),
    Column("sdpa_row_stride", "int64", True, "configuration"),
    Column("sfpu_bcast_dim", "string", True, "configuration"),
    Column("sfpu_bcast_normalize", "string", True, "configuration"),
    Column("sign_magnitude", "bool", True, "configuration"),
    Column("sfpu_reduce_dispatch", "string", True, "configuration"),
    Column("signal_granularity", "int64", True, "configuration"),
    Column("softmax_k", "int64", True, "configuration"),
    Column("softmax_num_rows", "int64", True, "configuration"),
    Column("srca_reuse_count", "int64", True, "configuration"),
    Column("sfploadmacro", "string", True, "configuration"),
    Column("stable_sort", "string", True, "configuration"),
    Column("stochastic_rounding", "string", True, "configuration"),
    Column("ternary_scalar_bits", "int64", True, "configuration"),
    Column("throttle_level", "int64", True, "configuration"),
    Column("tilize", "string", True, "configuration"),
    Column("unpack_block", "string", True, "configuration"),
    Column("top32_mode", "int64", True, "configuration"),
    Column("top32_result_stride", "int64", True, "configuration"),
    Column("top_min", "bool", True, "configuration"),
    Column("topk_pack_alias", "int64", True, "configuration"),
    Column("topk_score_half", "int64", True, "configuration"),
    Column("blaze_compat", "bool", True, "configuration"),
    Column("chunk_base", "int64", True, "configuration"),
    Column("chunk_base_mode", "string", True, "configuration"),
    Column("copy_only", "bool", True, "configuration"),
    Column("core_id", "int64", True, "configuration"),
    Column("cumsum_compensated", "bool", True, "configuration"),
    Column("first_chunk", "int64", True, "configuration"),
    Column("fused_e2e", "bool", True, "configuration"),
    Column("fused_reduce", "bool", True, "configuration"),
    Column("gate", "string", True, "configuration"),
    Column("gated_alpha_bits", "int64", True, "configuration"),
    Column("gated_limit_bits", "int64", True, "configuration"),
    Column("gated_out_scale_bits", "int64", True, "configuration"),
    Column("gated_scale_bits", "int64", True, "configuration"),
    Column("group_id", "int64", True, "configuration"),
    Column("group_shift", "int64", True, "configuration"),
    Column("index_op", "string", True, "configuration"),
    Column("k", "int64", True, "configuration"),
    Column("live_rows", "int64", True, "configuration"),
    Column("lsb_row_major", "bool", True, "configuration"),
    Column("num_chunks", "int64", True, "configuration"),
    Column("num_rows", "int64", True, "configuration"),
    Column("reinit_after_copy", "bool", True, "configuration"),
    Column("reinit_per_block", "bool", True, "configuration"),
    Column("scale_flags", "string", True, "configuration"),
    Column("scan_chain", "bool", True, "configuration"),
    Column("seg_base", "int64", True, "configuration"),
    Column("sort_direction", "string", True, "configuration"),
    Column("sort_mode", "string", True, "configuration"),
    Column("tail_elements", "int64", True, "configuration"),
    Column("unpack_full_transpose", "bool", True, "configuration"),
    Column("unpack_reinit_period", "int64", True, "configuration"),
    Column("unpack_transpose_faces", "string", True, "configuration"),
    Column("unpack_transpose_within_face", "string", True, "configuration"),
    Column("up", "string", True, "configuration"),
    Column("valid_scores", "int64", True, "configuration"),
    Column("vector_mode", "string", True, "configuration"),
    Column("via_wrappers", "bool", True, "configuration"),
    Column("held_addrmod", "bool", True, "configuration"),
    Column("use_runtime", "bool", True, "configuration"),
    Column("value_bits", "int64", True, "configuration"),
    Column("zero_point_bits", "int64", True, "configuration"),
    Column("zero_pad_total_rows", "int64", True, "configuration"),
    Column("zero_pad_valid_rows", "int64", True, "configuration"),
    Column("dest_layout", "string", True, "configuration"),
    Column("num_calls", "int64", True, "configuration"),
    Column("preserve", "bool", True, "configuration"),
    Column("rearm", "bool", True, "configuration"),
    Column("transpose", "bool", True, "configuration"),
    Column("clear_src", "bool", True, "configuration"),
    Column("in0_tile_r_dim", "int64", True, "configuration"),
    Column("producer_kt", "int64", True, "configuration"),
    Column("reuse_kt", "int64", True, "configuration"),
    Column("reuse_nt", "int64", True, "configuration"),
    Column("kt_dim", "int64", True, "configuration"),
    Column("nt_dim", "int64", True, "configuration"),
    Column("compression_case", "string", True, "configuration"),
    Column("capacity", "int64", True, "configuration"),
    Column("cos_base", "int64", True, "configuration"),
    Column("cos_sin_per_row", "bool", True, "configuration"),
    Column("cs_stride", "int64", True, "configuration"),
    Column("fused_cos_sin", "bool", True, "configuration"),
    Column("has_scale", "bool", True, "configuration"),
    Column("ht", "int64", True, "configuration"),
    Column("scale_fp32", "int64", True, "configuration"),
    Column("sin_base", "int64", True, "configuration"),
    Column("tile_h", "int64", True, "configuration"),
    Column("wt", "int64", True, "configuration"),
    Column("x_base", "int64", True, "configuration"),
    Column("x_stride", "int64", True, "configuration"),
    Column("chunk_size", "int64", True, "configuration"),
    Column("dest_tiles", "int64", True, "configuration"),
    Column("h16_tile_index", "int64", True, "configuration"),
    Column("hadamard_normalize", "bool", True, "configuration"),
    Column("bank_mask", "int64", True, "configuration"),
    Column("global_bank_shift", "int64", True, "configuration"),
    Column("my_bank", "int64", True, "configuration"),
    Column("out_shift", "int64", True, "configuration"),
    Column("sparse_k_iterations", "int64", True, "configuration"),
    Column("within_bank_mask", "int64", True, "configuration"),
    Column("logit_softcap_polynomial", "bool", True, "configuration"),
    Column("b2d_base", "int64", True, "configuration"),
    Column("d2b_dst", "int64", True, "configuration"),
    Column("do_extra_scale", "bool", True, "configuration"),
    Column("eps", "int64", True, "configuration"),
    Column("extra_scale", "int64", True, "configuration"),
    Column("field", "int64", True, "configuration"),
    Column("from_hi", "int64", True, "configuration"),
    Column("from_lo", "int64", True, "configuration"),
    Column("grouped", "bool", True, "configuration"),
    Column("idx_offset", "int64", True, "configuration"),
    Column("mode", "int64", True, "configuration"),
    Column("output_tiles", "int64", True, "configuration"),
    Column("pre_copy4rows", "bool", True, "configuration"),
    Column("produce_run", "bool", True, "configuration"),
    Column("read_base", "int64", True, "configuration"),
    Column("reload", "bool", True, "configuration"),
    Column("row_dst", "int64", True, "configuration"),
    Column("row_dst_2", "int64", True, "configuration"),
    Column("row_src", "int64", True, "configuration"),
    Column("row_src_2", "int64", True, "configuration"),
    Column("scale", "int64", True, "configuration"),
    Column("sanitize_output", "bool", True, "configuration"),
    Column("second_copy", "bool", True, "configuration"),
    Column("sections", "int64", True, "configuration"),
    Column("sigmoid", "bool", True, "configuration"),
    Column("softmax", "bool", True, "configuration"),
    Column("srcb", "int64", True, "configuration"),
    Column("srcb_2", "int64", True, "configuration"),
    Column("sub_op", "int64", True, "configuration"),
    Column("to_hi", "int64", True, "configuration"),
    Column("to_lo", "int64", True, "configuration"),
    Column("topk", "int64", True, "configuration"),
    Column("transpose_of_faces", "bool", True, "configuration"),
    Column("eps_bits", "int64", True, "configuration"),
    Column("extra_scale_bits", "int64", True, "configuration"),
    Column("full_sort", "bool", True, "configuration"),
    Column("generate_indices", "bool", True, "configuration"),
    Column("normalize", "bool", True, "configuration"),
    Column("num_selected_experts", "int64", True, "configuration"),
    Column("num_total_experts", "int64", True, "configuration"),
    Column("scale_bits", "int64", True, "configuration"),
    Column("scores_include_bias", "bool", True, "configuration"),
    Column("spread_biased_scores", "bool", True, "configuration"),
    Column("zero_tail", "bool", True, "configuration"),
    Column("fast_approx", "bool", True, "configuration"),
    Column("input_scale_bits", "int64", True, "configuration"),
    Column("typed_bf16_store", "bool", True, "configuration"),
    # timing (complete {mean, std} x base grid — see _TIMING_COLUMNS above)
    *_TIMING_COLUMNS,
    # ── provenance: stamped by the publish layer, never emitted by a test ──
    Column("test_name", "string", False, "identity", origin="ci"),
    Column("commit_sha", "string", False, "provenance", origin="ci"),
    Column("arch", "string", False, "provenance", origin="ci"),
    Column("run_id", "string", False, "provenance", origin="ci"),
    Column("timestamp", "string", False, "provenance", origin="ci"),
    # pr | nightly | baseline
    Column("pipeline", "string", False, "provenance", origin="ci"),
    Column(
        "pr_number", "string", True, "provenance", origin="ci"
    ),  # NULL for nightly and baseline runs
]

# Views onto the one schema, by who fills each column. The converter validates a
# test's report against OUTPUT_SCHEMA; the publish layer stamps PROVENANCE. Both
# derive from DB_SCHEMA, so there is a single source of truth.
OUTPUT_SCHEMA = [c for c in DB_SCHEMA if c.origin == "test"]
PROVENANCE = [c for c in DB_SCHEMA if c.origin == "ci"]

MANDATORY = [c.name for c in DB_SCHEMA if not c.nullable]

# Columns a test emits but the published table intentionally drops. The converter
# removes them instead of failing on an unknown column.
#   TEXT_SIZE(...)  — per-stage ELF code size; not used by the gate
#   <RUN_TYPE>_<metric>  — counter-derived metrics, only produced under
#   --enable-perf-counters, which no pipeline passes
DROPPED_COLUMNS = {
    "TEXT_SIZE(L1_TO_L1)",
    "TEXT_SIZE(MATH_ISOLATE)",
    "TEXT_SIZE(PACK_ISOLATE)",
    "TEXT_SIZE(UNPACK_ISOLATE)",
} | {
    metric_column(run_type, base)
    for run_type in RUN_TYPE_NAMES
    for metric in METRIC_BASES
    for base in (metric, stat_column(metric, MEAN), stat_column(metric, STD))
}

# Row identity: one test config in one run. The sweep-parameter columns (which
# vary per test) complete the key on top of these fixed columns.
ROW_KEY = ["test_name", "commit_sha", "arch", "run_id"]

# TODO(canonicalization, deferred — see #51245): some columns name the same thing
# differently across tests and are not yet unified, e.g.
#   - c_dimm / k_dimm / r_dimm  vs  in0_c_dim / ct_dim
#   - formats.input_A / formats.output  vs  input_format / output_format
# Picking one canonical name per concept needs sign-off, so don't merge them here.
