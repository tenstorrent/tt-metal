# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# Parameter values the LLK perf merge gate skips (SKIP) or keeps (KEEP, functions in GROUPS) with
# --merge-gate-subset, per architecture and test function. ttsim coverage shows the tests that remain
# execute every branch edge, Tensix instruction form and config field of the full suite, plus the
# smallest and largest problem size of each code path. tests/ttsim_coverage/skip_rule.py writes SKIP
# and KEEP. Values that SKIP does not list (new ones too) run; values that KEEP does not list do not.

import re

_PARAM = re.compile(r"-(?=[A-Za-z_][A-Za-z0-9_.]*:)")

# Axes that count as one axis whose value is the tuple of theirs.
GROUPS = {
    "test_perf_math_matmul": [
        [
            "rt_dim",
            "ct_dim",
            "kt_dim",
            "num_blocks",
            "input_tile_dimensions",
            "throttle",
            "row_mop",
            "unpack_transpose_faces",
        ],
        ["formats", "dest_acc", "dest_sync", "math_fidelity"],
    ],
}


def test_id_params(function, test_id):
    """Axis -> value from a test id "key:value-key:value"; an id without keys is axis "id"."""
    if not re.match(r"[A-Za-z_][A-Za-z0-9_.]*:", test_id):
        return {"id": test_id} if test_id else {}
    params = dict(part.partition(":")[::2] for part in _PARAM.split(test_id))
    for group in GROUPS.get(function, []):
        params["+".join(group)] = (
            "(" + ", ".join(str(params.pop(k, None)) for k in group) + ")"
        )
    return params


SKIP = {
    "blackhole": {
        "perf_bcast.py::test_perf_unpack_bcast": {"formats": ["UInt32->UInt32"]},
        "perf_block_max8.py::test_perf_block_max8": {
            "id": [
                "True-32-run_types0-negative_zero-0-0",
                "True-32-run_types0-negative_zero-0-3",
                "True-32-run_types0-negative_zero-0-7",
                "True-32-run_types0-negative_zero-1024-0",
                "True-32-run_types0-negative_zero-1024-3",
                "True-32-run_types0-negative_zero-513-0",
                "True-32-run_types0-negative_zero-513-3",
                "True-32-run_types0-negative_zero-8-0",
                "True-32-run_types0-negative_zero-8-3",
                "True-32-run_types0-random-0-3",
                "True-32-run_types0-random-0-7",
                "True-32-run_types0-random-1024-0",
                "True-32-run_types0-random-1024-3",
                "True-32-run_types0-random-513-0",
                "True-32-run_types0-random-513-3",
                "True-32-run_types0-random-8-0",
                "True-32-run_types0-random-8-3",
                "True-32-run_types0-random-8-7",
            ]
        },
        "perf_csa_index_remap.py::test_perf_csa_index_remap": {
            "row_offset": ["0", "7"]
        },
        "perf_dense_pack_untilize.py::test_perf_pack_untilize": {
            "input_dimensions": ["[32, 32]", "[32, 64]"],
            "r_dim": ["8"],
        },
        "perf_eltwise_bcast_col_custom.py::test_perf_eltwise_bcast_col_custom": {
            "ct_dim": ["3", "5", "7"]
        },
        "perf_eltwise_binary.py::test_perf_eltwise_binary": {
            "formats": ["Bfp4_b->Float32", "Float32->Float32"],
            "input_dimensions": [
                "[1, 128]",
                "[1, 256]",
                "[128, 16]",
                "[16, 64]",
                "[256, 32]",
                "[32, 128]",
            ],
        },
        "perf_eltwise_binary.py::test_perf_eltwise_binary_bfp4_b": {
            "input_dimensions": [
                "[1, 128]",
                "[1, 256]",
                "[128, 16]",
                "[16, 64]",
                "[32, 128]",
                "[32, 256]",
                "[32, 64]",
            ]
        },
        "perf_eltwise_binary_broadcast.py::test_perf_eltwise_binary_bfp4_b_broadcast": {
            "input_dimensions": [
                "[1, 128]",
                "[1, 256]",
                "[128, 16]",
                "[16, 64]",
                "[32, 128]",
                "[32, 256]",
                "[32, 64]",
            ]
        },
        "perf_eltwise_binary_broadcast.py::test_perf_eltwise_binary_broadcast": {
            "formats": ["Bfp4_b->Float32", "Float32->Float32"],
            "input_dimensions": [
                "[1, 128]",
                "[1, 256]",
                "[128, 16]",
                "[16, 64]",
                "[256, 32]",
                "[32, 128]",
            ],
        },
        "perf_eltwise_binary_reuse_dest.py::test_perf_eltwise_binary_reuse_dest": {
            "input_dimensions": [
                "[1, 512]",
                "[128, 32]",
                "[16, 256]",
                "[16, 32]",
                "[2, 256]",
                "[256, 16]",
                "[256, 32]",
                "[256, 64]",
                "[32, 256]",
                "[32, 512]",
                "[512, 16]",
                "[64, 256]",
            ],
            "output_dimensions": ["[1, 256]", "[128, 16]", "[256, 16]", "[32, 256]"],
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_add_top_row": {
            "formats": ["Int32->Int32"]
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_atan2": {
            "formats": ["Float32->Float16_b"]
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_bf16_rne": {
            "mathop": ["SfpuElwrsub"]
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_div": {
            "formats": ["Float32->Float16_b"]
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_eq_ne": {
            "formats": ["Float32->Float16_b"]
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_float": {
            "formats": ["Bfp8_b->Float32", "Float32->Bfp8_b", "Float32->Float16_b"],
            "mathop": ["SfpuElwrsub"],
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_float_comparison": {
            "formats": ["Float32->Float16_b"]
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_float_extended": {
            "formats": ["Bfp8_b->Float32", "Float32->Bfp8_b", "Float32->Float16_b"]
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_isclose": {
            "formats": ["Float32->Float16_b"]
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_logsigmoid": {
            "formats": ["Float32->Float16_b"]
        },
        "perf_eltwise_unary_datacopy.py::test_perf_eltwise_unary_datacopy": {
            "formats": ["Float32->Float32", "Fp8_e4m3->Float16_b", "Fp8_e4m3->Float32"]
        },
        "perf_eltwise_unary_sfpu.py::test_perf_eltwise_unary_sfpu": {
            "mathop": ["SigmoidAppx"]
        },
        "perf_eltwise_unary_typecast.py::test_perf_eltwise_unary_typecast": {
            "formats": ["Int32->UInt8"]
        },
        "perf_fast_tilize_full.py::test_perf_fast_tilize_bfp": {
            "formats": ["Float16_b->Bfp4_b", "Float32->Bfp8_b"]
        },
        "perf_fast_tilize_metal_api.py::test_perf_fast_tilize_metal_api": {
            "dimensions": ["(1, 4)"]
        },
        "perf_fast_untilize.py::test_perf_fast_untilize": {
            "dest_sync": ["Full"],
            "loop_factor": ["32"],
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate": {
            "approx": ["Yes"]
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate_combine_finalize": {
            "softmax": ["False"]
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate_copy4rows": {
            "src_dst": ["(0, 4)", "(4, 8)"]
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate_grouped": {
            "approx": ["Yes"]
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate_grouped_single_face": {
            "scaling": ["(False, 0.0)", "(True, 0.5)", "(True, 1.75)"]
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate_merge4_top8": {
            "perf_config_index": ["1"]
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate_place_field": {
            "dst": ["(4, 6)"],
            "src": ["(8, 12)"],
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate_produce_run": {
            "idx_offset": ["256"],
            "store": ["(0, 2)"],
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate_relocate_run": {
            "placement": ["(0, 2, 8, 10)", "(0, 4, 8, 12)", "(4, 6, 0, 2)"]
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate_step1_hi": {
            "knobs": ["(0, 8)"]
        },
        "perf_hadamard.py::test_perf_hadamard_h128": {"fidelity": ["HiFi2", "HiFi3"]},
        "perf_matmul.py::test_perf_matmul": {
            "ct_dim": ["3", "5", "6", "7"],
            "formats": [
                "Bfp8_b->Float16_b",
                "Float16_b->Bfp8_b",
                "Float16_b->Float16_b",
                "Float32->Float32",
            ],
            "rt_dim": ["16", "8"],
        },
        "perf_matmul_custom.py::test_perf_matmul_custom": {
            "dimensions": [
                "([128, 128], [128, 64])",
                "([128, 32], [32, 32])",
                "([128, 32], [32, 64])",
                "([128, 64], [64, 32])",
                "([128, 64], [64, 64])",
                "([128, 96], [96, 32])",
                "([128, 96], [96, 64])",
                "([160, 128], [128, 32])",
                "([160, 32], [32, 32])",
                "([160, 64], [64, 32])",
                "([160, 96], [96, 32])",
                "([224, 96], [96, 32])",
                "([32, 128], [128, 128])",
                "([32, 128], [128, 160])",
                "([32, 128], [128, 192])",
                "([32, 128], [128, 224])",
                "([32, 128], [128, 256])",
                "([32, 128], [128, 32])",
                "([32, 128], [128, 64])",
                "([32, 128], [128, 96])",
                "([32, 32], [32, 128])",
                "([32, 32], [32, 160])",
                "([32, 32], [32, 192])",
                "([32, 32], [32, 224])",
                "([32, 32], [32, 256])",
                "([32, 32], [32, 64])",
                "([32, 32], [32, 96])",
                "([32, 64], [64, 128])",
                "([32, 64], [64, 160])",
                "([32, 64], [64, 192])",
                "([32, 64], [64, 224])",
                "([32, 64], [64, 256])",
                "([32, 64], [64, 32])",
                "([32, 64], [64, 64])",
                "([32, 64], [64, 96])",
                "([32, 96], [96, 128])",
                "([32, 96], [96, 160])",
                "([32, 96], [96, 192])",
                "([32, 96], [96, 224])",
                "([32, 96], [96, 256])",
                "([32, 96], [96, 32])",
                "([32, 96], [96, 64])",
                "([32, 96], [96, 96])",
                "([64, 128], [128, 32])",
                "([64, 64], [64, 32])",
                "([64, 64], [64, 64])",
                "([64, 96], [96, 128])",
                "([64, 96], [96, 32])",
                "([64, 96], [96, 64])",
                "([96, 128], [128, 32])",
                "([96, 128], [128, 64])",
                "([96, 32], [32, 32])",
                "([96, 32], [32, 64])",
                "([96, 64], [64, 32])",
                "([96, 64], [64, 64])",
                "([96, 96], [96, 32])",
                "([96, 96], [96, 64])",
            ],
            "formats": ["Float16_b->Float16_b", "Float16_b->Float32"],
        },
        "perf_matmul_custom.py::test_perf_matmul_custom_odd_reuse": {
            "dimensions": [
                "([128, 64], [64, 96])",
                "([160, 32], [32, 96])",
                "([96, 32], [32, 128])",
                "([96, 32], [32, 160])",
                "([96, 64], [64, 128])",
                "([96, 64], [64, 96])",
            ]
        },
        "perf_matmul_custom.py::test_perf_matmul_custom_throttle": {
            "formats": ["Float16_b->Float32", "Float32->Float16_b"]
        },
        "perf_pack.py::test_perf_pack": {
            "formats": ["Float32->Float32"],
            "input_dimensions": ["[32, 64]"],
            "relu_type": ["MinThresholdRelu", "NoRelu"],
        },
        "perf_pack_l1_acc.py::test_perf_pack_l1_acc": {"l1_acc": ["Yes"]},
        "perf_pack_rows.py::test_perf_pack_rows": {
            "dimensions": ["[128, 32]", "[32, 128]", "[32, 64]", "[32, 96]"],
            "num_rows_to_pack": ["16", "50"],
        },
        "perf_pack_rows_to_addr.py::test_perf_pack_rows_to_addr": {
            "dimensions": ["[128, 32]", "[32, 128]", "[32, 64]", "[96, 32]"],
            "num_rows_to_pack": ["16"],
        },
        "perf_pack_tiny_tile_reconfig.py::test_perf_pack_tiny_tile_reconfig": {
            "num_tiles": ["4"]
        },
        "perf_pack_untilize.py::test_perf_pack_untilize": {
            "formats": [
                "Bfp4_b->Float16_b",
                "Bfp8_b->Float32",
                "Bfp8_b->Fp8_e4m3",
                "Float16_b->Float16_b",
                "Float32->Float16_b",
                "Fp8_e4m3->Float16_b",
            ]
        },
        "perf_rmsnorm_bcast_scalar_dest_reuse.py::test_perf_rmsnorm_bcast_scalar_dest_reuse": {
            "clear_dest": ["False"],
            "math_fidelity": ["HiFi2", "HiFi3"],
            "num_tiles": ["3"],
        },
        "perf_rmsnorm_bcast_scalar_dest_reuse.py::test_perf_rmsnorm_bcast_scalar_dest_reuse_partial_faces": {
            "math_fidelity": ["HiFi2", "HiFi3"]
        },
        "perf_rmsnorm_bcast_scalar_dest_reuse.py::test_perf_rmsnorm_bcast_scalar_dest_reuse_unpack_full_transpose": {
            "math_fidelity": ["HiFi2", "HiFi3"]
        },
        "perf_rope.py::test_perf_rope": {"stride": ["64"]},
        "perf_rope.py::test_perf_rope_fused_cos_sin": {
            "scale": ["-2.0"],
            "tile_h": ["1", "2", "4"],
        },
        "perf_rope.py::test_perf_rope_fused_dest_precision": {
            "case": [
                "(1, 1, 64, 32, False, -2.0, True)",
                "(1, 2, 32, 8, True, None, False)",
                "(1, 2, 64, 16, False, 0.0, False)",
                "(1, 2, 64, 2, True, -2.0, False)",
                "(2, 1, 64, 1, False, None, False)",
            ]
        },
        "perf_sdpa_bcast_col_srca_srcb_reuse.py::test_perf_sdpa_bcast_col_srca_srcb_reuse": {
            "math_fidelity": ["HiFi3", "HiFi4"]
        },
        "perf_sdpa_custom_mm.py::test_perf_sdpa_custom_mm": {
            "shape": ["(4, 128, 96)", "(8, 256, 128)"]
        },
        "perf_sfpu_add_rsqrt.py::test_perf_sfpu_add_rsqrt": {"addend": ["1e-05"]},
        "perf_sfpu_add_rsqrt.py::test_perf_sfpu_add_rsqrt_input_scale": {
            "input_scale": ["0.00013950892857142856"]
        },
        "perf_sfpu_binop_scalar.py::test_perf_sfpu_binop_scalar": {
            "mathop": ["ScalarAdd", "ScalarDiv", "ScalarSub"]
        },
        "perf_sfpu_clamped_silu.py::test_perf_sfpu_clamped_silu": {
            "scalars": ["(1.0, 1.702)"]
        },
        "perf_sfpu_generic_moe_gate_topk.py::test_perf_sfpu_generic_moe_gate_biased_scores": {
            "full_sort": ["False"],
            "num_total_experts": ["128"],
            "scores_include_bias": ["False"],
        },
        "perf_sfpu_generic_moe_gate_topk.py::test_perf_sfpu_generic_moe_gate_biased_scores_multiple_faces": {
            "normalize": ["False"]
        },
        "perf_sfpu_generic_moe_gate_topk.py::test_perf_sfpu_generic_moe_gate_partial_face": {
            "normalize": ["False"],
            "num_selected_experts": ["12", "8"],
            "num_total_experts": ["128", "144", "192", "32", "48", "64", "80"],
        },
        "perf_sfpu_generic_moe_gate_topk.py::test_perf_sfpu_generic_moe_gate_topk": {
            "full_sort": ["False"],
            "normalize": ["False"],
            "num_selected_experts": ["10", "11", "12", "13", "14", "8", "9"],
        },
        "perf_sfpu_logit_softcap.py::test_perf_sfpu_logit_softcap": {
            "cap": ["0.5", "1.0"],
            "formats": ["Float16_b->Float32", "Float32->Float16_b"],
        },
        "perf_sfpu_logit_softcap.py::test_perf_sfpu_logit_softcap_polynomial": {
            "cap": ["0.5", "1.0"]
        },
        "perf_sfpu_sampling.py::test_perf_sfpu_sampling": {"op": ["ge"]},
        "perf_sfpu_sdpa.py::test_perf_sfpu_sdpa": {
            "variant": [
                "ExpPoly_scale-1",
                "ExpPoly_scale0.25",
                "ExpPoly_scale1",
                "RecipIter_apxNo",
                "Softplus_beta1_thr2.00391",
                "Softplus_beta2_thr2.00391",
            ]
        },
        "perf_sfpu_sdpa_fw.py::test_perf_sfpu_sdpa_fw": {
            "variant": [
                "(<SdpaFwOp.Recip: 0>, 49024, <DestSync.Half: 'SyncHalf'>, <ApproximationMode.Yes: True>)"
            ]
        },
        "perf_sfpu_softmax_k.py::test_perf_sfpu_softmax_k": {
            "formats": ["Float16_b->Float32", "Float32->Float16_b"],
            "k": ["10", "12", "14", "4", "8"],
        },
        "perf_sfpu_zero_pad.py::test_perf_sfpu_zero_pad": {
            "formats": ["Float16_b->Float32", "Float32->Float16_b"],
            "row_range": ["(0, 16)", "(16, 16)", "(2, 4)", "(8, 16)"],
        },
        "perf_topk_pack_supplied_indices.py::test_perf_topk_pack_supplied_indices": {
            "alias_sync": [
                "(1, <DestSync.Full: 'SyncFull'>)",
                "(1, <DestSync.Half: 'SyncHalf'>)",
                "(2, <DestSync.Full: 'SyncFull'>)",
            ]
        },
        "perf_topk_xl.py::test_perf_topk_xl_add_lsb_indices_row_major": {
            "blaze_compat": ["False"]
        },
        "perf_topk_xl.py::test_perf_topk_xl_chunk_base": {
            "chunk_base_mode": ["Runtime", "Static"]
        },
        "perf_topk_xl.py::test_perf_topk_xl_fused_e2e_segment_base": {
            "seg_base_chunks": ["96"]
        },
        "perf_topk_xl.py::test_perf_topk_xl_rebuild_columns": {
            "blaze_compat": ["False"],
            "sort_direction": ["Descending"],
        },
        "perf_topk_xl.py::test_perf_topk_xl_separate_indices": {
            "group_shift": ["11", "20"]
        },
        "perf_topk_xl_split.py::test_perf_topk_xl_split": {
            "is_perf": [
                "True-k1024-chunks32-tail1024-rows1-planted1024-bf16-seg0",
                "True-k1024-chunks32-tail1024-rows1-planted1024-bf16-seg0-asc",
                "True-k1024-chunks32-tail300-rows2-planted1024-bf16-seg0",
                "True-k1024-chunks8-tail1024-rows1-signed-bf16-seg0",
                "True-k2048-chunks24-tail2048-rows3-planted2048-bf16-seg0",
                "True-k2048-chunks4-tail1500-rows1-positive-bf16-seg0",
                "True-k2048-chunks5-tail2048-rows2-positive-bf16-seg0",
                "True-k2048-chunks8-tail2048-rows1-signed-bf16-seg0",
                "True-k512-chunks32-tail512-rows1-positive-bf16-seg0",
            ]
        },
        "perf_unpack_A_sdpa.py::test_perf_unpack_A_sdpa": {
            "is_perf": [
                "True-in_Bfp8_b-out_Bfp8_b-num_faces_1-face_r_dim_16-input_dim_32x32",
                "True-in_Bfp8_b-out_Bfp8_b-num_faces_2-face_r_dim_16-input_dim_32x32",
                "True-in_Bfp8_b-out_Bfp8_b-num_faces_4-face_r_dim_16-input_dim_32x32",
                "True-in_Bfp8_b-out_Float16_b-num_faces_1-face_r_dim_16-input_dim_32x32",
                "True-in_Bfp8_b-out_Float16_b-num_faces_2-face_r_dim_16-input_dim_32x32",
                "True-in_Bfp8_b-out_Float16_b-num_faces_4-face_r_dim_16-input_dim_32x32",
                "True-in_Bfp8_b-out_Float32-num_faces_2-face_r_dim_16-input_dim_32x32",
                "True-in_Float16_b-out_Bfp8_b-num_faces_1-face_r_dim_16-input_dim_32x32",
                "True-in_Float16_b-out_Bfp8_b-num_faces_2-face_r_dim_16-input_dim_32x32",
                "True-in_Float16_b-out_Bfp8_b-num_faces_4-face_r_dim_16-input_dim_32x32",
                "True-in_Float16_b-out_Float16_b-num_faces_1-face_r_dim_16-input_dim_32x32",
                "True-in_Float16_b-out_Float16_b-num_faces_2-face_r_dim_1-input_dim_1x32",
                "True-in_Float16_b-out_Float16_b-num_faces_2-face_r_dim_16-input_dim_32x32",
                "True-in_Float16_b-out_Float16_b-num_faces_2-face_r_dim_2-input_dim_2x32",
                "True-in_Float16_b-out_Float16_b-num_faces_2-face_r_dim_4-input_dim_4x32",
                "True-in_Float16_b-out_Float16_b-num_faces_2-face_r_dim_8-input_dim_8x32",
                "True-in_Float16_b-out_Float16_b-num_faces_4-face_r_dim_16-input_dim_32x32",
                "True-in_Float16_b-out_Float32-num_faces_1-face_r_dim_16-input_dim_32x32",
                "True-in_Float16_b-out_Float32-num_faces_2-face_r_dim_16-input_dim_32x32",
                "True-in_Float32-out_Bfp8_b-num_faces_1-face_r_dim_16-input_dim_32x32",
                "True-in_Float32-out_Bfp8_b-num_faces_2-face_r_dim_16-input_dim_32x32",
                "True-in_Float32-out_Float16_b-num_faces_1-face_r_dim_16-input_dim_32x32",
                "True-in_Float32-out_Float16_b-num_faces_2-face_r_dim_1-input_dim_1x32",
                "True-in_Float32-out_Float16_b-num_faces_2-face_r_dim_16-input_dim_32x32",
                "True-in_Float32-out_Float16_b-num_faces_2-face_r_dim_2-input_dim_2x32",
                "True-in_Float32-out_Float16_b-num_faces_2-face_r_dim_4-input_dim_4x32",
                "True-in_Float32-out_Float16_b-num_faces_2-face_r_dim_8-input_dim_8x32",
                "True-in_Float32-out_Float32-num_faces_2-face_r_dim_16-input_dim_32x32",
                "True-in_Float32-out_Float32-num_faces_4-face_r_dim_16-input_dim_32x32",
            ]
        },
        "perf_unpack_reduce_col_tilizeA_strided.py::test_perf_unpack_reduce_col_tilizeA_strided": {
            "dest_acc": ["No"],
            "formats": ["Float32->Float16_b", "Float32->Float32"],
            "tile_cnt": ["8"],
            "tile_dimensions": ["[32, 32]"],
        },
        "perf_unpack_tilize.py::test_perf_unpack_tilize_float": {
            "formats": [
                "Float16_b->Float16_b",
                "Float16_b->Float32",
                "Float32->Bfp8_b",
                "Float32->Float32",
                "Fp8_e4m3->Float16_b",
                "Fp8_e4m3->Fp8_e4m3",
            ],
            "input_dimensions": [
                "[128, 128]",
                "[128, 160]",
                "[128, 192]",
                "[128, 224]",
                "[128, 256]",
                "[128, 32]",
                "[128, 64]",
                "[128, 96]",
                "[160, 128]",
                "[160, 192]",
                "[160, 224]",
                "[160, 256]",
                "[160, 32]",
                "[160, 96]",
                "[192, 128]",
                "[192, 192]",
                "[192, 224]",
                "[192, 256]",
                "[192, 32]",
                "[192, 64]",
                "[192, 96]",
                "[224, 64]",
                "[224, 96]",
                "[256, 128]",
                "[256, 160]",
                "[256, 192]",
                "[256, 224]",
                "[256, 32]",
                "[256, 96]",
                "[32, 128]",
                "[32, 160]",
                "[32, 192]",
                "[32, 224]",
                "[32, 256]",
                "[32, 64]",
                "[32, 96]",
                "[64, 160]",
                "[64, 192]",
                "[64, 224]",
                "[64, 256]",
                "[64, 32]",
                "[64, 64]",
                "[64, 96]",
                "[96, 128]",
                "[96, 256]",
                "[96, 32]",
                "[96, 64]",
            ],
        },
        "perf_unpack_tilize.py::test_perf_unpack_tilize_int": {
            "input_dimensions": ["[32, 64]"]
        },
        "perf_unpack_transpose.py::test_perf_unpack_transpose": {
            "unpack_transpose_within_face": ["No"]
        },
    },
    "wormhole": {
        "perf_bcast.py::test_perf_unpack_bcast": {"formats": ["UInt32->UInt32"]},
        "perf_eltwise_bcast_col_custom.py::test_perf_eltwise_bcast_col_custom": {
            "ct_dim": ["3", "5", "6", "7"]
        },
        "perf_eltwise_binary.py::test_perf_eltwise_binary": {
            "formats": ["Bfp4_b->Float32", "Float32->Float32"],
            "input_dimensions": [
                "[1, 128]",
                "[1, 256]",
                "[128, 16]",
                "[16, 64]",
                "[256, 32]",
                "[32, 128]",
            ],
        },
        "perf_eltwise_binary.py::test_perf_eltwise_binary_bfp4_b": {
            "input_dimensions": [
                "[1, 128]",
                "[1, 256]",
                "[128, 16]",
                "[16, 64]",
                "[32, 128]",
                "[32, 256]",
                "[32, 64]",
            ]
        },
        "perf_eltwise_binary_broadcast.py::test_perf_eltwise_binary_bfp4_b_broadcast": {
            "input_dimensions": [
                "[1, 128]",
                "[1, 256]",
                "[128, 16]",
                "[16, 64]",
                "[32, 128]",
                "[32, 64]",
            ]
        },
        "perf_eltwise_binary_broadcast.py::test_perf_eltwise_binary_broadcast": {
            "formats": ["Bfp4_b->Float32", "Float32->Float32"],
            "input_dimensions": [
                "[1, 128]",
                "[1, 256]",
                "[128, 16]",
                "[16, 64]",
                "[256, 32]",
                "[32, 128]",
            ],
        },
        "perf_eltwise_binary_reuse_dest.py::test_perf_eltwise_binary_reuse_dest": {
            "input_dimensions": [
                "[1, 512]",
                "[16, 256]",
                "[16, 32]",
                "[2, 256]",
                "[256, 16]",
                "[256, 32]",
                "[256, 64]",
                "[32, 128]",
                "[32, 256]",
                "[32, 512]",
                "[512, 16]",
                "[64, 256]",
            ],
            "output_dimensions": ["[1, 256]", "[16, 128]", "[256, 16]", "[32, 256]"],
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_atan2": {
            "formats": ["Float32->Float16_b"]
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_bf16_rne": {
            "mathop": ["SfpuElwrsub"]
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_div": {
            "formats": ["Float32->Float16_b"]
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_eq_ne": {
            "formats": ["Float32->Float16_b"]
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_float": {
            "formats": ["Bfp8_b->Float32", "Float32->Bfp8_b", "Float32->Float16_b"],
            "mathop": ["SfpuElwrsub"],
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_float_comparison": {
            "formats": ["Float32->Float16_b"]
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_float_extended": {
            "formats": ["Bfp8_b->Float32", "Float32->Bfp8_b", "Float32->Float16_b"]
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_int": {
            "mathop": ["SfpuElwsub"]
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_isclose": {
            "formats": ["Float32->Float16_b"]
        },
        "perf_eltwise_binary_sfpu.py::test_perf_eltwise_binary_sfpu_logsigmoid": {
            "formats": ["Float32->Float16_b"]
        },
        "perf_eltwise_unary_sfpu.py::test_perf_eltwise_unary_sfpu": {
            "mathop": ["SigmoidAppx"]
        },
        "perf_eltwise_unary_typecast.py::test_perf_eltwise_unary_typecast": {
            "formats": ["Int32->UInt8"]
        },
        "perf_fast_tilize.py::test_fast_tilize_perf": {
            "input_dimensions": [
                "(2, 4)",
                "(2, 5)",
                "(2, 7)",
                "(3, 2)",
                "(3, 3)",
                "(3, 4)",
                "(4, 2)",
                "(4, 3)",
                "(5, 2)",
                "(6, 2)",
                "(7, 2)",
                "(8, 2)",
            ]
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate": {
            "softmax": ["False"]
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate_combine_finalize": {
            "softmax": ["False"]
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate_copy4rows": {
            "src_dst": ["(0, 4)", "(4, 8)"]
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate_grouped_single_face": {
            "approx": ["Yes"],
            "scaling": ["(False, 0.0)", "(True, 0.5)", "(True, 1.75)"],
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate_merge4_top8": {
            "perf_config_index": ["1"]
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate_place_field": {
            "dst": ["(4, 6)"],
            "src": ["(8, 12)"],
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate_produce_run": {
            "idx_offset": ["256"],
            "store": ["(0, 2)"],
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate_relocate_run": {
            "placement": ["(0, 2, 8, 10)", "(0, 4, 8, 12)", "(4, 6, 0, 2)"]
        },
        "perf_generalized_moe_gate.py::test_perf_generalized_moe_gate_step1_hi": {
            "knobs": ["(0, 8)"]
        },
        "perf_matmul.py::test_perf_matmul": {
            "ct_dim": ["3", "5", "6", "7"],
            "formats": [
                "Bfp8_b->Float16_b",
                "Float16_b->Bfp8_b",
                "Float16_b->Float16_b",
                "Float32->Float32",
            ],
            "rt_dim": ["16", "8"],
        },
        "perf_matmul_custom.py::test_perf_matmul_custom": {
            "dimensions": [
                "([128, 32], [32, 32])",
                "([128, 32], [32, 64])",
                "([128, 64], [64, 32])",
                "([128, 96], [96, 32])",
                "([128, 96], [96, 64])",
                "([160, 128], [128, 32])",
                "([160, 32], [32, 32])",
                "([160, 64], [64, 32])",
                "([160, 96], [96, 32])",
                "([192, 128], [128, 32])",
                "([192, 32], [32, 32])",
                "([192, 64], [64, 32])",
                "([192, 96], [96, 32])",
                "([224, 128], [128, 32])",
                "([224, 32], [32, 32])",
                "([224, 64], [64, 32])",
                "([224, 96], [96, 32])",
                "([256, 32], [32, 32])",
                "([256, 64], [64, 32])",
                "([256, 96], [96, 32])",
                "([32, 128], [128, 160])",
                "([32, 128], [128, 32])",
                "([32, 128], [128, 64])",
                "([32, 128], [128, 96])",
                "([32, 32], [32, 128])",
                "([32, 32], [32, 160])",
                "([32, 32], [32, 64])",
                "([32, 32], [32, 96])",
                "([32, 64], [64, 128])",
                "([32, 64], [64, 160])",
                "([32, 64], [64, 256])",
                "([32, 64], [64, 32])",
                "([32, 64], [64, 64])",
                "([32, 64], [64, 96])",
                "([32, 96], [96, 128])",
                "([32, 96], [96, 160])",
                "([32, 96], [96, 224])",
                "([32, 96], [96, 32])",
                "([32, 96], [96, 64])",
                "([32, 96], [96, 96])",
                "([64, 128], [128, 32])",
                "([64, 128], [128, 96])",
                "([64, 32], [32, 96])",
                "([64, 64], [64, 128])",
                "([64, 64], [64, 32])",
                "([64, 64], [64, 64])",
                "([64, 96], [96, 32])",
                "([64, 96], [96, 64])",
                "([64, 96], [96, 96])",
                "([96, 128], [128, 32])",
                "([96, 32], [32, 32])",
                "([96, 64], [64, 32])",
                "([96, 64], [64, 64])",
                "([96, 96], [96, 32])",
            ],
            "formats": ["Float16_b->Float16_b", "Float16_b->Float32"],
        },
        "perf_matmul_custom.py::test_perf_matmul_custom_odd_reuse": {
            "dimensions": [
                "([96, 32], [32, 128])",
                "([96, 32], [32, 160])",
                "([96, 64], [64, 128])",
                "([96, 64], [64, 96])",
            ]
        },
        "perf_pack.py::test_perf_pack": {
            "input_dimensions": ["[32, 64]"],
            "relu_type": ["NoRelu"],
        },
        "perf_pack_rows.py::test_perf_pack_rows": {
            "dimensions": ["[128, 32]", "[32, 128]", "[32, 64]", "[32, 96]"],
            "num_rows_to_pack": ["16", "50"],
        },
        "perf_pack_rows_to_addr.py::test_perf_pack_rows_to_addr": {
            "dimensions": ["[32, 128]", "[32, 64]", "[32, 96]", "[64, 64]"],
            "num_rows_to_pack": ["16", "50"],
        },
        "perf_pack_untilize.py::test_perf_pack_untilize": {
            "formats": ["Bfp8_b->Float16_b", "Float16_b->Float32"]
        },
        "perf_sfpu_binop_scalar.py::test_perf_sfpu_binop_scalar": {
            "mathop": ["ScalarDiv", "ScalarSub"]
        },
        "perf_sfpu_sdpa.py::test_perf_sfpu_sdpa": {
            "variant": [
                "ExpPoly_scale-1",
                "ExpPoly_scale0.25",
                "ExpPoly_scale1",
                "RecipIter_apxYes",
                "Softplus_beta1_thr2.00391",
                "Softplus_beta1_thr20",
                "Softplus_beta2_thr2.00391",
            ]
        },
        "perf_sfpu_sdpa_fw.py::test_perf_sfpu_sdpa_fw": {
            "variant": [
                "(<SdpaFwOp.Recip: 0>, 49024, <DestSync.Half: 'SyncHalf'>, <ApproximationMode.Yes: True>)"
            ]
        },
        "perf_unpack_reduce_col_tilizeA_strided.py::test_perf_unpack_reduce_col_tilizeA_strided": {
            "formats": ["Float32->Float16_b"]
        },
        "perf_unpack_tilize.py::test_perf_unpack_tilize_float": {
            "formats": ["Float16_b->Float16_b", "Float32->Float32"],
            "input_dimensions": [
                "[128, 128]",
                "[128, 160]",
                "[128, 192]",
                "[128, 224]",
                "[128, 256]",
                "[128, 32]",
                "[128, 64]",
                "[128, 96]",
                "[160, 128]",
                "[160, 192]",
                "[160, 224]",
                "[160, 256]",
                "[160, 32]",
                "[160, 64]",
                "[160, 96]",
                "[192, 128]",
                "[192, 192]",
                "[192, 224]",
                "[192, 256]",
                "[192, 32]",
                "[192, 64]",
                "[192, 96]",
                "[224, 256]",
                "[224, 32]",
                "[224, 64]",
                "[224, 96]",
                "[256, 128]",
                "[256, 160]",
                "[256, 192]",
                "[256, 224]",
                "[256, 32]",
                "[256, 64]",
                "[256, 96]",
                "[32, 128]",
                "[32, 160]",
                "[32, 192]",
                "[32, 224]",
                "[32, 256]",
                "[32, 64]",
                "[32, 96]",
                "[64, 128]",
                "[64, 160]",
                "[64, 192]",
                "[64, 224]",
                "[64, 64]",
                "[64, 96]",
                "[96, 128]",
                "[96, 256]",
                "[96, 32]",
                "[96, 64]",
            ],
        },
        "perf_unpack_tilize.py::test_perf_unpack_tilize_int": {
            "input_dimensions": ["[32, 64]"]
        },
        "perf_unpack_transpose.py::test_perf_unpack_transpose": {
            "unpack_transpose_within_face": ["No"]
        },
    },
}

KEEP = {
    "blackhole": {
        "perf_math_matmul.py::test_perf_math_matmul": {
            "formats+dest_acc+dest_sync+math_fidelity": [
                "(Bfp8_b->Bfp8_b, No, Full, HiFi4)",
                "(Bfp8_b->Bfp8_b, No, Half, HiFi2)",
                "(Bfp8_b->Bfp8_b, Yes, Full, HiFi2)",
                "(Bfp8_b->Bfp8_b, Yes, Full, HiFi3)",
                "(Bfp8_b->Bfp8_b, Yes, Full, HiFi4)",
                "(Bfp8_b->Bfp8_b, Yes, Full, LoFi)",
                "(Bfp8_b->Bfp8_b, Yes, Half, HiFi2)",
                "(Bfp8_b->Bfp8_b, Yes, Half, HiFi3)",
                "(Bfp8_b->Bfp8_b, Yes, Half, HiFi4)",
                "(Bfp8_b->Bfp8_b, Yes, Half, LoFi)",
                "(Bfp8_b->Float16_b, No, Full, LoFi)",
                "(Bfp8_b->Float16_b, No, Half, HiFi2)",
                "(Bfp8_b->Float16_b, No, Half, HiFi3)",
                "(Bfp8_b->Float16_b, No, Half, HiFi4)",
                "(Bfp8_b->Float16_b, No, Half, LoFi)",
                "(Bfp8_b->Float16_b, Yes, Full, HiFi3)",
                "(Bfp8_b->Float32, No, Full, HiFi2)",
                "(Bfp8_b->Float32, No, Full, HiFi3)",
                "(Bfp8_b->Float32, No, Full, HiFi4)",
                "(Bfp8_b->Float32, Yes, Full, HiFi2)",
                "(Bfp8_b->Float32, Yes, Full, HiFi4)",
                "(Bfp8_b->Float32, Yes, Full, LoFi)",
                "(Bfp8_b->Float32, Yes, Half, HiFi2)",
                "(Bfp8_b->Float32, Yes, Half, HiFi3)",
                "(Bfp8_b->Float32, Yes, Half, HiFi4)",
                "(Bfp8_b->Float32, Yes, Half, LoFi)",
                "(Float16_b->Bfp8_b, No, Full, HiFi2)",
                "(Float16_b->Bfp8_b, Yes, Full, HiFi2)",
                "(Float16_b->Bfp8_b, Yes, Half, HiFi4)",
                "(Float16_b->Bfp8_b, Yes, Half, LoFi)",
                "(Float16_b->Float16_b, No, Half, HiFi3)",
                "(Float16_b->Float16_b, No, Half, HiFi4)",
                "(Float16_b->Float16_b, No, Half, LoFi)",
                "(Float16_b->Float32, No, Full, LoFi)",
                "(Float32->Bfp8_b, No, Full, HiFi4)",
                "(Float32->Bfp8_b, Yes, Full, HiFi3)",
                "(Float32->Bfp8_b, Yes, Full, HiFi4)",
                "(Float32->Bfp8_b, Yes, Full, LoFi)",
                "(Float32->Bfp8_b, Yes, Half, HiFi2)",
                "(Float32->Bfp8_b, Yes, Half, HiFi3)",
                "(Float32->Float16_b, No, Half, HiFi2)",
                "(Float32->Float16_b, Yes, Half, HiFi2)",
                "(Float32->Float32, No, Full, HiFi2)",
                "(Float32->Float32, No, Full, HiFi3)",
                "(Float32->Float32, No, Full, HiFi4)",
                "(Float32->Float32, Yes, Full, HiFi2)",
                "(Float32->Float32, Yes, Full, HiFi3)",
                "(Float32->Float32, Yes, Full, HiFi4)",
                "(Float32->Float32, Yes, Full, LoFi)",
                "(Float32->Float32, Yes, Half, HiFi3)",
                "(Float32->Float32, Yes, Half, HiFi4)",
                "(Float32->Float32, Yes, Half, LoFi)",
            ],
            "rt_dim+ct_dim+kt_dim+num_blocks+input_tile_dimensions+throttle+row_mop+unpack_transpose_faces": [
                "(1, 1, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(1, 1, 4, 1, ((32, 32), (32, 32)), 5, False, Yes)",
                "(1, 16, 1, 1, ((1, 32), (32, 32)), 0, False, No)",
                "(1, 16, 1, 1, ((4, 32), (32, 32)), 0, False, No)",
                "(1, 16, 4, 1, ((32, 32), (32, 32)), 0, True, No)",
                "(1, 16, 4, 1, ((32, 32), (32, 32)), 0, True, Yes)",
                "(1, 16, 4, 1, ((32, 32), (32, 32)), 5, False, No)",
                "(1, 2, 1, 1, ((16, 32), (32, 32)), 0, False, No)",
                "(1, 2, 1, 1, ((2, 32), (32, 32)), 0, False, No)",
                "(1, 2, 1, 1, ((8, 32), (32, 32)), 0, False, No)",
                "(1, 2, 4, 1, ((32, 32), (32, 32)), 0, True, Yes)",
                "(1, 2, 4, 1, ((32, 32), (32, 32)), 5, False, Yes)",
                "(1, 3, 1, 1, ((32, 32), (32, 32)), 0, True, Yes)",
                "(1, 4, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(1, 6, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(1, 6, 4, 1, ((32, 32), (32, 32)), 5, False, Yes)",
                "(1, 8, 1, 1, ((16, 32), (32, 32)), 0, False, No)",
                "(1, 8, 1, 1, ((2, 32), (32, 32)), 0, False, No)",
                "(1, 8, 1, 1, ((32, 32), (32, 32)), 0, False, Yes)",
                "(1, 8, 1, 1, ((8, 32), (32, 32)), 0, False, No)",
                "(1, 8, 1, 4, ((32, 32), (32, 32)), 0, False, No)",
                "(1, 8, 4, 1, ((32, 32), (32, 32)), 0, True, Yes)",
                "(16, 1, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(2, 1, 1, 1, ((32, 32), (32, 32)), 0, True, No)",
                "(2, 1, 1, 1, ((32, 32), (32, 32)), 5, False, Yes)",
                "(2, 1, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(2, 1, 4, 1, ((32, 32), (32, 32)), 0, False, No)",
                "(2, 1, 4, 1, ((32, 32), (32, 32)), 0, True, No)",
                "(2, 2, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(2, 2, 4, 1, ((32, 32), (32, 32)), 0, False, No)",
                "(2, 2, 4, 1, ((32, 32), (32, 32)), 0, True, No)",
                "(2, 3, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(2, 4, 1, 1, ((32, 32), (32, 32)), 0, False, Yes)",
                "(2, 4, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(2, 4, 4, 1, ((32, 32), (32, 32)), 0, True, Yes)",
                "(2, 8, 1, 1, ((32, 32), (32, 32)), 0, True, Yes)",
                "(2, 8, 1, 4, ((32, 32), (32, 32)), 0, False, No)",
                "(4, 1, 4, 1, ((32, 32), (32, 32)), 0, False, No)",
                "(4, 2, 4, 1, ((32, 32), (32, 32)), 0, True, Yes)",
                "(4, 4, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(4, 4, 4, 1, ((32, 32), (32, 32)), 5, False, Yes)",
                "(8, 1, 4, 1, ((32, 32), (32, 32)), 0, False, No)",
                "(8, 2, 4, 1, ((32, 32), (32, 32)), 0, False, Yes)",
                "(8, 2, 4, 1, ((32, 32), (32, 32)), 5, False, Yes)",
            ],
        }
    },
    "wormhole": {
        "perf_math_matmul.py::test_perf_math_matmul": {
            "formats+dest_acc+dest_sync+math_fidelity": [
                "(Bfp8_b->Bfp8_b, No, Full, HiFi2)",
                "(Bfp8_b->Bfp8_b, No, Full, HiFi3)",
                "(Bfp8_b->Bfp8_b, No, Full, HiFi4)",
                "(Bfp8_b->Bfp8_b, No, Full, LoFi)",
                "(Bfp8_b->Bfp8_b, No, Half, HiFi2)",
                "(Bfp8_b->Bfp8_b, No, Half, HiFi3)",
                "(Bfp8_b->Bfp8_b, No, Half, HiFi4)",
                "(Bfp8_b->Bfp8_b, No, Half, LoFi)",
                "(Bfp8_b->Bfp8_b, Yes, Full, HiFi2)",
                "(Bfp8_b->Bfp8_b, Yes, Full, HiFi3)",
                "(Bfp8_b->Bfp8_b, Yes, Full, HiFi4)",
                "(Bfp8_b->Bfp8_b, Yes, Full, LoFi)",
                "(Bfp8_b->Bfp8_b, Yes, Half, HiFi2)",
                "(Bfp8_b->Bfp8_b, Yes, Half, HiFi3)",
                "(Bfp8_b->Bfp8_b, Yes, Half, HiFi4)",
                "(Bfp8_b->Bfp8_b, Yes, Half, LoFi)",
                "(Bfp8_b->Float16_b, No, Full, LoFi)",
                "(Bfp8_b->Float32, No, Full, HiFi2)",
                "(Bfp8_b->Float32, No, Full, HiFi3)",
                "(Bfp8_b->Float32, No, Full, HiFi4)",
                "(Bfp8_b->Float32, No, Half, HiFi2)",
                "(Bfp8_b->Float32, No, Half, HiFi3)",
                "(Bfp8_b->Float32, No, Half, HiFi4)",
                "(Bfp8_b->Float32, No, Half, LoFi)",
                "(Bfp8_b->Float32, Yes, Full, HiFi2)",
                "(Bfp8_b->Float32, Yes, Full, HiFi3)",
                "(Bfp8_b->Float32, Yes, Full, HiFi4)",
                "(Bfp8_b->Float32, Yes, Full, LoFi)",
                "(Bfp8_b->Float32, Yes, Half, HiFi2)",
                "(Bfp8_b->Float32, Yes, Half, HiFi3)",
                "(Bfp8_b->Float32, Yes, Half, HiFi4)",
                "(Bfp8_b->Float32, Yes, Half, LoFi)",
                "(Float16_b->Bfp8_b, No, Full, LoFi)",
                "(Float16_b->Float16_b, No, Full, HiFi2)",
                "(Float16_b->Float32, No, Full, LoFi)",
                "(Float16_b->Float32, Yes, Half, LoFi)",
                "(Float32->Bfp8_b, No, Full, HiFi2)",
                "(Float32->Bfp8_b, No, Full, HiFi3)",
                "(Float32->Bfp8_b, No, Full, HiFi4)",
                "(Float32->Bfp8_b, No, Half, HiFi2)",
                "(Float32->Bfp8_b, No, Half, HiFi3)",
                "(Float32->Bfp8_b, No, Half, HiFi4)",
                "(Float32->Bfp8_b, No, Half, LoFi)",
                "(Float32->Bfp8_b, Yes, Full, HiFi2)",
                "(Float32->Bfp8_b, Yes, Full, HiFi3)",
                "(Float32->Bfp8_b, Yes, Full, HiFi4)",
                "(Float32->Bfp8_b, Yes, Full, LoFi)",
                "(Float32->Bfp8_b, Yes, Half, HiFi2)",
                "(Float32->Bfp8_b, Yes, Half, HiFi3)",
                "(Float32->Bfp8_b, Yes, Half, HiFi4)",
                "(Float32->Bfp8_b, Yes, Half, LoFi)",
                "(Float32->Float16_b, Yes, Half, LoFi)",
                "(Float32->Float32, No, Full, HiFi3)",
                "(Float32->Float32, No, Full, HiFi4)",
                "(Float32->Float32, No, Half, HiFi2)",
                "(Float32->Float32, No, Half, HiFi3)",
                "(Float32->Float32, No, Half, HiFi4)",
                "(Float32->Float32, No, Half, LoFi)",
                "(Float32->Float32, Yes, Full, HiFi2)",
                "(Float32->Float32, Yes, Full, HiFi3)",
                "(Float32->Float32, Yes, Full, HiFi4)",
                "(Float32->Float32, Yes, Full, LoFi)",
                "(Float32->Float32, Yes, Half, HiFi2)",
                "(Float32->Float32, Yes, Half, HiFi3)",
                "(Float32->Float32, Yes, Half, HiFi4)",
            ],
            "rt_dim+ct_dim+kt_dim+num_blocks+input_tile_dimensions+throttle+row_mop+unpack_transpose_faces": [
                "(1, 1, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(1, 16, 1, 1, ((1, 32), (32, 32)), 0, False, No)",
                "(1, 16, 1, 1, ((16, 32), (32, 32)), 0, False, No)",
                "(1, 16, 1, 1, ((2, 32), (32, 32)), 0, False, No)",
                "(1, 16, 1, 1, ((4, 32), (32, 32)), 0, False, No)",
                "(1, 16, 4, 1, ((32, 32), (32, 32)), 5, False, No)",
                "(1, 2, 1, 1, ((8, 32), (32, 32)), 0, False, No)",
                "(1, 4, 4, 1, ((32, 32), (32, 32)), 0, False, Yes)",
                "(1, 4, 4, 1, ((32, 32), (32, 32)), 5, False, Yes)",
                "(1, 6, 1, 1, ((32, 32), (32, 32)), 5, False, No)",
                "(1, 6, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(1, 6, 4, 1, ((32, 32), (32, 32)), 5, False, Yes)",
                "(1, 8, 1, 1, ((32, 32), (32, 32)), 0, False, No)",
                "(1, 8, 1, 1, ((8, 32), (32, 32)), 0, False, No)",
                "(16, 1, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(2, 1, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(2, 1, 4, 1, ((32, 32), (32, 32)), 5, False, Yes)",
                "(2, 2, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(2, 2, 4, 1, ((32, 32), (32, 32)), 0, False, Yes)",
                "(2, 2, 4, 1, ((32, 32), (32, 32)), 5, False, Yes)",
                "(2, 3, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(4, 1, 4, 1, ((32, 32), (32, 32)), 0, False, Yes)",
                "(4, 2, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(4, 2, 4, 1, ((32, 32), (32, 32)), 0, False, Yes)",
                "(4, 2, 4, 1, ((32, 32), (32, 32)), 5, False, Yes)",
                "(4, 4, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(4, 4, 4, 1, ((32, 32), (32, 32)), 5, False, Yes)",
                "(8, 1, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(8, 1, 4, 1, ((32, 32), (32, 32)), 5, False, Yes)",
                "(8, 2, 1, 4, ((32, 32), (32, 32)), 0, False, Yes)",
                "(8, 2, 4, 1, ((32, 32), (32, 32)), 5, False, Yes)",
            ],
        }
    },
}
