# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""
Known Quasar failures of the generated tier-1 op cases, applied as pytest marks by ``graph_case.case_params``.

Hand-maintained (not generated): regenerating the tests keeps it. Keys are the op name (``_OP`` of a test
file) and the case id, or ``"*"`` for every case of the op, single- and multi-device. A case id hashes its
record, so an entry stops matching when its record changes; that case then runs unmarked.

* ``XFAIL``: the op does not support the recorded path on Quasar yet (validate rejects it, the program
  is not ported, or the output is wrong). Non-strict, so a fix shows up as XPASS: remove the entry then.
* ``SKIP_ON_SIM``: the case aborts the simulator process (``UnimplementedFunctionality``), which would end
  the pytest session; skipped only when ``TT_METAL_SIMULATOR`` is set.
* ``HANG``: the case did not finish on the simulator and the run had to be killed; always skipped.
* ``XFAIL_SLOW_DISPATCH``: fails only under ``TT_METAL_SLOW_DISPATCH_MODE``.

``TIER1_OPS_RUN_KNOWN=1`` drops every mark here, to re-check the list; ``TIER1_OPS_RUN_KNOWN=sim`` (or ``hang``,
``xfail``, or a comma list such as ``sim,xfail``) drops only those kinds.

Source: single-device simulator run of 2026-12-11 (Grendel, slow dispatch).
"""

import os

import pytest

_DMK = "not ported: program builds a legacy DataMovementKernel"
_BLACKHOLE_ONLY = "op validate requires arch == BLACKHOLE"
# Multi-device cases have not run on Quasar; these come from reading each op's program factory. Paths are under
# ttnn/cpp/ttnn/operations/.
_SA_DMK = "static analysis, not run: legacy DataMovementKernel (TT_FATAL on Quasar, kernel.hpp:671) at "
_SA_CHRONOLOGY_U32 = (
    "static analysis, not run: chronology DFB is UInt32 (experimental/quasar/kda/factory/chronology_binding.hpp:90), "
    "rejected by ValidateProgramSpec on Quasar (metal2 validation/resource/dfb.cpp:158-164)"
)

XFAIL: dict[str, dict[str, str]] = {
    # ---- whole ops --------------------------------------------------------------------------------------
    "ttnn.experimental.kda.affine_exclusive_scan": {"*": _BLACKHOLE_ONLY},
    "ttnn.experimental.kda.chain_affine_transforms": {"*": _BLACKHOLE_ONLY},
    "ttnn.experimental.kda.prepare_chunk_recurrence": {"*": _BLACKHOLE_ONLY},
    "ttnn.experimental.indexer_score_dsa": {"*": _BLACKHOLE_ONLY},
    "ttnn.experimental.indexer_score_msa": {"*": _BLACKHOLE_ONLY},
    "ttnn.experimental.topk_large_indices": {"*": _BLACKHOLE_ONLY},
    "ttnn.experimental.kda.qkv_causal_conv1d_silu": {
        "*": "kernel 'qkv_causal_conv1d_silu' fails to compile for Quasar"
    },
    # ---- multi-device ops (static analysis of the factories; not run: no multi-device Quasar run yet) -------
    "ttnn.all_gather": {
        "*": _SA_DMK + "ccl/all_gather/device/all_gather_multicast_factory.cpp:252 (Quasar always picks Multicast)",
    },
    "ttnn.all_reduce": {
        "*": _SA_DMK
        + "ccl/all_reduce composite -> reduce_scatter + all_gather (ccl/reduce_scatter/device/reduce_scatter_program_factory.cpp:91)",
    },
    "ttnn.all_to_all_combine": {
        "*": _SA_DMK + "ccl/all_to_all_combine/device/all_to_all_combine_program_factory.cpp:256",
    },
    "ttnn.all_to_all_dispatch": {
        "*": _SA_DMK + "ccl/all_to_all_dispatch/device/all_to_all_dispatch_program_factory.cpp:404",
    },
    "ttnn.experimental.all_gather_async": {
        "*": _SA_DMK + "experimental/ccl/all_gather_async/device/all_gather_async_default_program_factory.cpp:474",
    },
    "ttnn.experimental.all_gather_async_reversed": {
        "*": _SA_DMK + "experimental/ccl/all_gather_async/device/all_gather_async_default_program_factory.cpp:474",
    },
    "ttnn.experimental.all_gather_concat": {
        "*": _SA_DMK + "experimental/ccl/all_gather_concat_heads_fused/device/all_gather_concat_program_factory.cpp:81",
    },
    "ttnn.experimental.all_gather_matmul_async": {
        "*": _SA_DMK
        + "experimental/ccl/all_gather_async/device/all_gather_async_default_program_factory.cpp:474 (fused AG builder)",
    },
    "ttnn.experimental.all_gather_minimal_matmul_async": {
        "*": _SA_DMK
        + "experimental/ccl/all_gather_minimal_matmul_async/device/all_gather_minimal_matmul_async_program_factory.cpp:1180",
    },
    "ttnn.experimental.all_reduce_async": {
        "*": _SA_DMK + "experimental/ccl/all_reduce_async/device/all_reduce_async_program_factory.cpp:443",
    },
    "ttnn.experimental.all_to_all_async_generic": {
        "*": _SA_DMK
        + "experimental/ccl/all_to_all_async_generic/device/all_to_all_async_generic_program_factory.cpp:697",
    },
    "ttnn.experimental.all_to_all_dispatch_metadata": {
        "*": _SA_DMK
        + "experimental/ccl/all_to_all_dispatch_metadata/device/all_to_all_dispatch_metadata_program_factory.cpp:80",
    },
    "ttnn.experimental.deepseek_prefill.combine": {
        "*": _SA_DMK + "experimental/quasar/deepseek_prefill/combine/device/combine_program_factory.cpp:907",
    },
    "ttnn.experimental.deepseek_prefill.dispatch": {
        "*": _SA_DMK + "experimental/quasar/deepseek_prefill/dispatch/device/dispatch_program_factory.cpp:734",
    },
    "ttnn.experimental.deepseek_prefill.dispatch_fabric2d": {
        "*": _SA_DMK
        + "experimental/quasar/deepseek_prefill/dispatch_fabric2d/device/dispatch_fabric2d_program_factory.cpp:455",
    },
    "ttnn.experimental.deepseek_prefill.offset_cumsum": {
        "*": _SA_DMK
        + "ccl/all_gather/device/all_gather_multicast_factory.cpp:252 (offset_cumsum.cpp:26 calls ttnn::all_gather)",
    },
    "ttnn.experimental.high_bw_all_gather": {
        "*": _SA_DMK + "experimental/quasar/high_bw_all_gather/device/high_bw_all_gather_fabric_factory.cpp:994",
    },
    "ttnn.experimental.kda.qkv_causal_conv1d_silu_with_carry": {
        "*": "static analysis, not run: same compute kernel as qkv_causal_conv1d_silu, which fails to compile for Quasar "
        "(experimental/quasar/kda/qkv_causal_conv1d_silu/device/qkv_causal_conv1d_silu_program_factory.cpp:442)",
    },
    "ttnn.experimental.kda.summarize_chunk_recurrence": {
        "*": _SA_CHRONOLOGY_U32,
    },
    "ttnn.experimental.llama_reduce_scatter": {
        "*": _SA_DMK + "experimental/ccl/llama_reduce_scatter/device/llama_reduce_scatter_program_factory.cpp:678",
    },
    "ttnn.experimental.llama_rs_create_heads": {
        "*": _SA_DMK
        + "experimental/ccl/llama_reduce_scatter_create_heads/device/llama_reduce_scatter_create_heads_program_factory.cpp:656",
    },
    "ttnn.experimental.llama_rs_matmul": {
        "*": _SA_DMK + "experimental/ccl/llama_reduce_scatter_matmul/device/rs_matmul_program_factory.cpp:26",
    },
    "ttnn.experimental.minimal_matmul_strided_reduce_scatter_async": {
        "*": _SA_DMK
        + "experimental/ccl/strided_reduce_scatter_async/device/strided_reduce_scatter_async_program.cpp:667",
    },
    "ttnn.experimental.moe_gpt": {
        "*": _SA_DMK + "experimental/ccl/moe_gpt/device/moe_gpt_program_factory.cpp:212",
    },
    "ttnn.experimental.neighbor_pad_async": {
        "*": _SA_DMK + "experimental/ccl/neighbor_pad_async/device/neighbor_pad_async_program_factory.cpp:505",
    },
    "ttnn.experimental.neighbor_pad_halo": {
        "*": _SA_DMK + "experimental/ccl/neighbor_pad_halo/device/neighbor_pad_halo_program_factory.cpp:158",
    },
    "ttnn.experimental.reduce_scatter_minimal_async": {
        "*": _SA_DMK
        + "experimental/ccl/reduce_scatter_minimal_async/device/reduce_scatter_minimal_async_program.cpp:420",
    },
    "ttnn.experimental.reduce_scatter_minimal_direct": {
        "*": _SA_DMK
        + "experimental/ccl/reduce_scatter_minimal_direct/device/reduce_scatter_minimal_direct_factory.cpp:393",
    },
    "ttnn.experimental.selective_reduce_combine": {
        "*": _SA_DMK
        + "experimental/ccl/moe/selective_reduce_combine/device/selective_reduce_combine_program_factory.cpp:688",
    },
    "ttnn.experimental.strided_all_gather_minimal_matmul_async": {
        "*": _SA_DMK + "experimental/ccl/strided_all_gather_async/device/strided_all_gather_async_program.cpp:368",
    },
    "ttnn.fused_rms_minimal": {
        "*": _SA_DMK + "experimental/ccl/rms_allgather/device/rms_allgather_program_factory.cpp:764",
    },
    "ttnn.reduce_scatter": {
        "*": _SA_DMK
        + "ccl/reduce_scatter/device/reduce_scatter_program_factory.cpp:91 -> reduce_scatter_minimal_async_program.cpp:420",
    },
    "ttnn.transformer.ring_distributed_scaled_dot_product_attention": {
        "*": _SA_DMK + "transformer/sdpa/device/ring_distributed_sdpa_program_factory.cpp:500",
    },
    "ttnn.transformer.ring_joint_scaled_dot_product_attention": {
        "*": _SA_DMK + "transformer/sdpa/device/ring_joint_sdpa_program_factory.cpp:3269",
    },
    "ttnn.transformer.sparse_ring_sdpa": {
        "*": _SA_DMK + "transformer/sdpa/device/sparse_ring_sdpa_program_factory.cpp:1512",
    },
    "ttnn.sampling": {
        "*": "sampling needs INT32 k / input_indices (no UInt32 tiles); the model passes UINT32",
    },
    "ttnn.addcmul": {
        "01_1x1x32x32_f32_i-dram_3d34a7": "FLOAT32 ternary addcmul gives wrong output (PCC 0)",
        "02_1x1x1x32_bf16_i-dram_5a7dc8": "row-broadcast ternary addcmul gives wrong output (PCC 0)",
    },
    "ttnn.lerp": {
        "01_1x1x32x32_f32_i-dram_d15199": "FLOAT32 ternary lerp with scalar broadcast gives wrong output (PCC 0)",
    },
    # ---- single cases -----------------------------------------------------------------------------------
    "ttnn.manual_seed": {
        "00_2_u32_i-dram_4e274c": "DFB 'user_ids' format UInt32 unsupported on Quasar",
    },
    "ttnn.add": {
        "01_2_bf16_i-dram_200658": "binary_ng Quasar gate: ADD bf16 ROW_MAJOR with b scalar, broadcast NONE",
        "02_1_i32_i-dram_9c556a": "binary_ng Quasar gate: ADD i32 ROW_MAJOR with b scalar, broadcast NONE",
        "07_1x1x1x1x32_bf16_i-dram_d62990": "binary_ng Quasar gate: ADD bf16 ROW_MAJOR with b bf16 ROW_MAJOR, broadcast NONE",
        "08_1_i32_i-dram_7a168b": "binary_ng Quasar gate: ADD i32 ROW_MAJOR with b i32 ROW_MAJOR, broadcast NONE",
        "21_1x1x8x32_f32_i-l1_486509": "binary_ng Quasar gate: ADD f32 TILE with b bf16 TILE, broadcast NONE",
        "24_1x1x32x32_i32_i-dram_6a6dae": "binary_ng Quasar gate: ADD i32 TILE with b i32 TILE, broadcast NONE",
        "25_1x1x32x32_i32_i-dram_69b722": "binary_ng Quasar gate: ADD i32 TILE with b i32 TILE, broadcast NONE",
        "26_1x1x32x32_i32_ws-l1_6a11cb": "binary_ng Quasar gate: ADD i32 TILE with b i32 TILE, broadcast NONE",
        "33_1x2x2x8x32_bf16_i-dram_496871": "binary_ng Quasar gate: ADD bf16 TILE with b f32 TILE, broadcast ROW_B",
    },
    "ttnn.argmax": {
        "00_1x1x1x32_bf16_i-dram_7816a5": "Gen2 forbids self-looped DM DFB 'src0' (kernel 'reader0')",
    },
    "ttnn.bitwise_and": {
        "00_2x32x32_i32_i-dram_d56fa4": "binary_ng Quasar gate: BITWISE_AND i32 ROW_MAJOR with b scalar, broadcast NONE",
    },
    "ttnn.bitwise_right_shift": {
        "00_2x32x1_i32_i-dram_a47d04": "binary_ng Quasar gate: RIGHT_SHIFT i32 ROW_MAJOR with b i32 ROW_MAJOR, broadcast ROW_B_COL_A",
    },
    "ttnn.clamped_silu_glu": {
        "00_1x1x32x32_bf16_i-dram_707f7d": _DMK,
    },
    "ttnn.clone": {
        "00_1x1x2x36_u16_i-dram_583405": "DFB 'src' format UInt16 unsupported on Quasar",
    },
    "ttnn.cumsum": {
        "01_8_i32_i-dram_500b4d": "cumsum INT32 output wrong on Quasar (7/8 values differ)",
        "02_19_u32_i-dram_e29f4e": "DFB 'cb_in' format UInt32 unsupported on Quasar",
    },
    "ttnn.divide": {
        "00_1x1x1x32_f32_i-dram_98b776": "Quasar divide binding has no rounding_mode",
        "02_2_bf16_i-dram_08ab10": "binary_ng Quasar gate: DIV bf16 ROW_MAJOR with b bf16 ROW_MAJOR, broadcast NONE",
    },
    "ttnn.dram_prefetcher": {
        "00_1x1x64x64_bf16_ws-dram_6702a8": "dram_prefetcher sub-device managers need fast dispatch",
    },
    "ttnn.eq": {
        "03_1x1x32x32_i32_i-dram_c1ed36": "binary_ng Quasar gate: EQ i32 TILE with b i32 TILE, broadcast COL_B",
        "04_2_bf16_i-dram_e10bc7": "binary_ng Quasar gate: EQ bf16 ROW_MAJOR with b bf16 ROW_MAJOR, broadcast NONE",
        "07_1x32_i32_i-dram_846562": "binary_ng Quasar gate: EQ i32 TILE with b i32 TILE, broadcast ROW_A_COL_B",
    },
    "ttnn.eq_": {
        "00_1x1x1x32_f32_i-dram_7c46a8": "binary_ng Quasar gate: EQ f32 TILE with b bf16 TILE, broadcast NONE",
    },
    "ttnn.experimental.conv3d": {
        "00_1x1x2x2x32_bf16_i-dram_3910c9": "conv3d multicasts on NOC_1; Quasar has one NoC",
    },
    "ttnn.experimental.deepseek.moe.deepseek_moe_gate": {
        "00_2x16x16_bf16_hs-l1_8c5c22": "DFB 'out' format UInt16 unsupported on Quasar",
    },
    "ttnn.experimental.deepseek_prefill.masked_bincount": {
        "00_128x4_u16_i-dram_54b83f": "kernel 'reader_masked_bincount' fails to compile for Quasar",
    },
    "ttnn.experimental.deepseek_prefill.moe_grouped_topk": {
        "00_64x128_f32_i-l1_ad1ea2": _DMK,
    },
    "ttnn.experimental.deepseek_prefill.update_padded_kv_cache": {
        "00_4x1x64x128_bf16_nd-dram_6aa158": _DMK,
        "01_1x1x64x128_bf16_nd-dram_6a7ee3": _DMK,
    },
    "ttnn.experimental.dit_fused_distributed_groupnorm": {
        "00_1x1x64x32_bf16_i-dram_57a1a7": _DMK,
        "01_1x1x64x32_bf16_i-dram_e73741": _DMK,
        "00_1x1x64x32_bf16_i-dram_mesh1x2_bb6b70": _SA_DMK
        + "experimental/ccl/dit_fused_distributed_groupnorm/device/dit_fused_distributed_groupnorm_program_factory.cpp:533",
        "01_1x1x64x32_bf16_i-dram_mesh1x2_02aade": _SA_DMK
        + "experimental/ccl/dit_fused_distributed_groupnorm/device/dit_fused_distributed_groupnorm_program_factory.cpp:533",
    },
    "ttnn.experimental.dit_fused_distributed_layernorm": {
        "00_1x1x64x64_bf16_i-dram_30f3d6": _DMK,
        "01_1x1x64x2048_bf16_i-dram_d7c13b": _DMK,
        "02_1x1x64x64_bf16_i-dram_84255b": _DMK,
        "03_1x1x64x2048_bf16_i-dram_eb6ed9": _DMK,
        "00_1x1x32x64_bf16_i-dram_mesh1x2_2136b2": _SA_DMK
        + "experimental/ccl/dit_fused_distributed_rmsnorm/device/dit_fused_distributed_rmsnorm_program_factory.cpp:1311",
        "01_1x1x64x3072_bf16_i-dram_mesh1x2_741079": _SA_DMK
        + "experimental/ccl/dit_fused_distributed_rmsnorm/device/dit_fused_distributed_rmsnorm_program_factory.cpp:1311",
        "02_1x1x64x64_bf16_i-dram_mesh1x2_d04f8a": _SA_DMK
        + "experimental/ccl/dit_fused_distributed_rmsnorm/device/dit_fused_distributed_rmsnorm_program_factory.cpp:1311",
    },
    "ttnn.experimental.dit_fused_distributed_rmsnorm": {
        "00_1x32x64x64_bf16_i-dram_05f7ef": _DMK,
        "00_1x1x32x256_bf16_i-dram_mesh1x2_4430dc": _SA_DMK
        + "experimental/ccl/dit_fused_distributed_rmsnorm/device/dit_fused_distributed_rmsnorm_program_factory.cpp:1311",
        "01_1x1x64x2560_bf16_i-dram_mesh1x2_a388dd": _SA_DMK
        + "experimental/ccl/dit_fused_distributed_rmsnorm/device/dit_fused_distributed_rmsnorm_program_factory.cpp:1311",
        "02_1x1x64x64_bf16_i-dram_mesh1x2_6b9351": _SA_DMK
        + "experimental/ccl/dit_fused_distributed_rmsnorm/device/dit_fused_distributed_rmsnorm_program_factory.cpp:1311",
        "03_1x1x32x64_bf16_i-dram_mesh1x2_839350": _SA_DMK
        + "experimental/ccl/dit_fused_distributed_rmsnorm/device/dit_fused_distributed_rmsnorm_program_factory.cpp:1311",
        "04_1x1x64x768_bf16_i-dram_mesh1x2_8dda76": _SA_DMK
        + "experimental/ccl/dit_fused_distributed_rmsnorm/device/dit_fused_distributed_rmsnorm_program_factory.cpp:1311",
        "05_1x1x64x3072_bf16_i-dram_mesh1x2_2976fa": _SA_DMK
        + "experimental/ccl/dit_fused_distributed_rmsnorm/device/dit_fused_distributed_rmsnorm_program_factory.cpp:1311",
        "06_1x1x64x448_bf16_i-dram_mesh1x2_31a797": _SA_DMK
        + "experimental/ccl/dit_fused_distributed_rmsnorm/device/dit_fused_distributed_rmsnorm_program_factory.cpp:1311",
        "07_1x1x64x1792_bf16_i-dram_mesh1x2_d4c116": _SA_DMK
        + "experimental/ccl/dit_fused_distributed_rmsnorm/device/dit_fused_distributed_rmsnorm_program_factory.cpp:1311",
        "08_1x1x64x3072_bf16_i-dram_mesh1x2_aba448": _SA_DMK
        + "experimental/ccl/dit_fused_distributed_rmsnorm/device/dit_fused_distributed_rmsnorm_program_factory.cpp:1311",
    },
    "ttnn.experimental.kda.recurrent_chunk_scan": {
        "00_1x1x32x64_f32_i-dram_d1a134": "DFB 'chronology_compute' format UInt32 unsupported on Quasar",
        "00_1x1x32x64_f32_i-l1_mesh1x2_35b048": _SA_CHRONOLOGY_U32,
    },
    "ttnn.experimental.dit_rms_norm_unary_fused": {
        "00_1x1x1x64x256_bf16_i-dram_ba5059": "fused SILU unknown to the unary op table on Quasar",
        "02_1x1x1x64x256_bf16_i-dram_39c663": "fused SILU unknown to the unary op table on Quasar",
        "05_1x1x1x64x256_bf16_i-dram_a577ab": "fused SILU unknown to the unary op table on Quasar",
        "07_1x1x1x1x256_bf16_i-dram_5c81e2": "fused SILU unknown to the unary op table on Quasar",
    },
    "ttnn.experimental.halo_scatter": {
        "00_108x64_bf16_i-dram_3e695e": _DMK,
    },
    "ttnn.experimental.nlp_create_qkv_heads_decode": {
        "03_1x1x32x1280_bf16_ws-l1_4fdcb0": "Gen2 forbids self-looped DM DFB 'batch_offset_reader' (kernel 'q_reader')",
    },
    "ttnn.experimental.rgb_to_yuv": {
        "00_3x2x32x32_bf16_i-dram_d42800": _DMK,
        "01_3x2x32x32_bf16_i-dram_c224c9": _DMK,
    },
    "ttnn.gather": {
        "00_1x1x32x1952_bf16_i-dram_32e81b": "Quasar gather needs a tile-aligned UINT16/UINT32 index tensor",
        "01_1x1x32x256_bf16_i-l1_7092dc": "Quasar gather needs a tile-aligned UINT16/UINT32 index tensor",
    },
    "ttnn.gelu": {
        "03_1x1x56x32_bf16_hs-l1_014307": "Gen2 forbids self-looped DM DFB 'in_shard' (kernel 'reader')",
    },
    "ttnn.group_norm": {
        "01_1x1x58x32_bf16_i-dram_7fe2eb": "group_norm with H*W not tile-aligned gives wrong output (PCC -0.14)",
        "00_1x1x64x32_bf16_i-dram_e5b16b": "group_norm use_welford=True is Wormhole/Blackhole only",
    },
    "ttnn.gt": {
        "01_32x32_i32_i-dram_b06536": "binary_ng Quasar gate: GT i32 TILE with b scalar, broadcast NONE",
    },
    "ttnn.le": {
        "00_2_bf16_i-dram_93ac81": "binary_ng Quasar gate: LE bf16 ROW_MAJOR with b bf16 ROW_MAJOR, broadcast NONE",
        "03_1x1x1x32_f32_i-dram_2c6f04": "binary_ng Quasar gate: LE f32 TILE with b f32 TILE, broadcast ROW_A_COL_B",
    },
    "ttnn.linear": {
        "20_1x1x32x64_bf16_ws-l1_ab8f97": "Quasar matmul factory borrows in1 as a DFB, so in1 must be L1-resident (record has it in DRAM)",
        "03_1x1x32x64_bf16_ws-l1_c30f19": "prefetcher ring matmul (global_cb + ring config) is not reproducible standalone; the default config rejects WIDTH_SHARDED in1",
        "44_1x1x32x64_bf16_ws-l1_ce20bd": "DRAM-sharded matmul lacks in0 multi-shard blocks (in0_block_w > in0 shard width)",
        "45_1x1x1x128_bf16_ws-l1_e6083d": "DRAM-sharded matmul lacks in0 multi-shard blocks (in0_block_w > in0 shard width)",
        "46_1x1x8x128_bf16_ws-l1_851e02": "DRAM-sharded matmul lacks in0 multi-shard blocks (in0_block_w > in0 shard width)",
        "00_1x1x32x64_mxfp8_ws-l1_48aeff": _DMK,
        "01_1x1x32x64_mxfp8_ws-l1_9115e4": _DMK,
        "12_1x1x1x64_bf16_i-l1_c9f03e": "Quasar 1D matmul fuses only RELU (SILU is an SFPU activation)",
        "18_1x1x1x32_mxfp8_ws-l1_431a89": "MXFP8 output magnitude 0.968x the reference (outside 1 +/- 0.02)",
        "19_1x1x16x64_mxfp8_ws-l1_4c5a9f": "1D matmul: local DFB cb_in0 has a producer but no consumer on an idle node",
    },
    "ttnn.logical_and": {
        "00_2_bf16_i-dram_aa81c2": "binary_ng Quasar gate: LOGICAL_AND bf16 ROW_MAJOR with b bf16 ROW_MAJOR, broadcast NONE",
    },
    "ttnn.logical_or": {
        "00_2_bf16_i-dram_40980b": "binary_ng Quasar gate: LOGICAL_OR bf16 ROW_MAJOR with b bf16 ROW_MAJOR, broadcast NONE",
    },
    "ttnn.matmul": {
        "00_1x1x32x64_bf16_ws-l1_9115e4": _DMK,
    },
    "ttnn.mean": {
        "05_1x1x2x2x32x2_bf16_i-dram_58f5ae": "Gen2 forbids self-looped DM DFB 'clear_value' (kernel 'reader')",
    },
    "ttnn.min": {
        "01_1x1x32x32_i32_i-dram_724442": "kernel 'reduce' fails to compile for Quasar",
    },
    "ttnn.minimum": {
        "01_1x1x32_u32_i-dram_630b5a": "DFB 'in' format UInt32 unsupported on Quasar",
    },
    "ttnn.moe_routing_remap": {
        "00_1x32_bf16_i-dram_6a3697": _DMK,
    },
    "ttnn.moreh_full": {
        "00_7e8363": "Gen2 forbids self-looped DM DFB 'fill_value_writer' (kernel 'writer')",
    },
    "ttnn.multiply": {
        "00_2_bf16_i-dram_29d9ea": "binary_ng Quasar gate: MUL bf16 ROW_MAJOR with b scalar, broadcast NONE",
        "07_32x32_i32_i-dram_079011": "binary_ng Quasar gate: MUL i32 TILE with b scalar, broadcast NONE",
        "16_1x2x32x32_bf16_i-dram_170f64": "binary_ng Quasar gate: MUL bf16 ROW_MAJOR with b bf16 ROW_MAJOR, broadcast NONE",
        "17_32x32_bf16_i-dram_5d3465": "binary_ng Quasar gate: MUL bf16 ROW_MAJOR with b bf16 ROW_MAJOR, broadcast NONE",
        "18__f32_i-dram_3b66ff": "binary_ng Quasar gate: MUL f32 ROW_MAJOR with b f32 ROW_MAJOR, broadcast NONE",
        "23_32x32_bf16_i-dram_1372ec": "binary_ng Quasar gate: MUL bf16 TILE with b bf16 TILE, broadcast NONE",
        "38_1x1x1x32_bf16_i-dram_679328": "binary_ng Quasar gate: MUL bf16 TILE with b f32 TILE, broadcast NONE",
        "47_1x2x2x8x32_bf16_i-dram_cc8037": "binary_ng Quasar gate: MUL bf16 TILE with b f32 TILE, broadcast ROW_B",
        "48_1x1x2x2x32_bf16_i-dram_3f6b6a": "binary_ng Quasar gate: MUL bf16 TILE with b f32 TILE, broadcast ROW_B",
    },
    "ttnn.pad": {
        "00_1x18_u32_i-dram_49077a": "DFB 'data_in' format UInt32 unsupported on Quasar",
        "01_1x2_u32_i-dram_ef82a7": "DFB 'data_in' format UInt32 unsupported on Quasar",
        "02_1x1x1x1_u32_i-dram_d27c32": "DFB 'cb_in0' format UInt32 unsupported on Quasar",
        "03_1x32_bf16_i-dram_bdc80a": "Gen2 forbids self-looped DM DFB 'cb_pad' (kernel 'reader')",
        "04_1x32x32_bf16_i-dram_82e8d0": "Gen2 forbids self-looped DM DFB 'cb_pad' (kernel 'writer')",
    },
    "ttnn.rms_norm_post_all_gather": {
        "00_1x1x1x256_bf16_i-dram_a08d08": "layernorm_distributed builds Gen1 compute configs only",
        "01_1x1x64x256_bf16_i-dram_7dfd28": "layernorm_distributed builds Gen1 compute configs only",
        "02_1x1x1x128_bf16_ws-l1_20a20f": "Gen2 forbids self-looped DM DFB 'scaler' (kernel 'writer_sender')",
    },
    "ttnn.rms_norm_pre_all_gather": {
        "00_1x1x1x256_bf16_i-dram_597dde": "layernorm_distributed builds Gen1 compute configs only",
        "01_1x1x64x256_bf16_i-dram_01f7ad": "layernorm_distributed builds Gen1 compute configs only",
    },
    "ttnn.to_memory_config": {
        "10_1x2x64_u16_hs-l1_45c98f": "DFB 's2i_input' format UInt16 unsupported on Quasar",
    },
    "ttnn.topk": {
        "03_1x1x32x64_f32_i-dram_239699": "Quasar topk supports BFLOAT16 input only (#63025)",
        "05_1x1x32x96_f32_i-dram_ab4cbc": "Quasar topk supports BFLOAT16 input only (#63025)",
    },
    "ttnn.transformer.chunk_gated_delta_rule": {
        "00_1x512x64_bf16_i-dram_032b5b": _DMK,
        "01_1x32x64_bf16_i-dram_d3550c": _DMK,
    },
    "ttnn.transformer.fused_recurrent_gated_delta_rule": {
        "01_1x1x1x128_f32_i-dram_dc1614": _DMK,
        "02_1x1x1x128_f32_i-dram_145884": _DMK,
        "00_1x1x1x128_f32_i-dram_18c7b5": _DMK,
        "03_1x1x1x128_f32_i-dram_722603": _DMK,
    },
    "ttnn.experimental.rotary_embedding_llama_fused_qk": {
        "*": "factory self-loops 10 compute DFBs on one Neo = 20 tile counters; Quasar has 16 (dataflow_buffer.cpp:1222)",
    },
    "ttnn.transformer.paged_scaled_dot_product_attention_decode": {
        "08_1x2x8x128_bf16_hs-l1_a2988d": "DFB 'page_table' format UInt16 unsupported on Quasar",
    },
    "ttnn.transformer.scaled_dot_product_attention": {
        "02_1x2x32x64_bf16_i-dram_b9ab0a": "Quasar SDPA copy has no output_concat_heads",
        "05_1x2x32x64_bf16_i-dram_0fa5a1": "Quasar SDPA copy has no output_concat_heads",
        "06_1x1x64x96_bf16_i-dram_aa5af8": "Quasar SDPA copy has no output_concat_heads",
        "12_1x1x16x96_bf16_i-dram_ab935e": "Quasar SDPA copy has no output_concat_heads",
        "16_1x1x64x128_bf16_i-dram_c85ba8": _DMK,
        "17_1x1x32x32_bf16_i-dram_0bbd2b": _DMK,
        "18_1x1x32x64_bf16_i-dram_87e284": _DMK,
        "19_2x1x64x128_bf16_i-dram_f6d193": _DMK,
        "20_2x2x32x32_bf16_i-dram_2f6d28": _DMK,
    },
    "ttnn.transpose": {
        "06_1x1x1x2x32x8_mxfp8_i-dram_406bd2": "Quasar MX transpose supports only the N<->C swap",
        "08_1x32x1x8_mxfp8_i-l1_702fed": "Quasar MX transpose supports only the N<->C swap",
        "09_1x32x8_mxfp8_i-l1_a3d69c": "Quasar MX transpose supports only the N<->C swap",
    },
    "ttnn.tril": {
        "00_32x32_bf16_i-dram_028a89": _DMK,
    },
    "ttnn.triu": {
        "00_19x19_bf16_i-dram_f1998a": _DMK,
    },
    "ttnn.untilize": {
        "07_1x1x32x32_u32_i-dram_a39f4f": "DFB 'in' format UInt32 unsupported on Quasar",
        "02_1x1x64x32_u32_i-dram_90b15f": "DFB 'in' format UInt32 unsupported on Quasar",
    },
    "ttnn.untilize_with_unpadding": {
        "00_1x1x64x4_u16_i-l1_51d3de": "DFB 'in' format UInt16 unsupported on Quasar",
    },
    "ttnn.to_layout": {
        "05_1x1x64x32_u32_i-dram_926c3d": "DFB 'in' format UInt32 unsupported on Quasar",
        "11_1x1x16x1_u32_i-dram_04fe9a": "DFB 'in' format UInt32 unsupported on Quasar",
        "15_1x1x64x32_u32_i-dram_90ccb1": "DFB 'in' format UInt32 unsupported on Quasar",
        "19_1x1056_u32_i-dram_423eb6": "DFB 'in' format UInt32 unsupported on Quasar",
        "21_1x1x1x32_u32_i-dram_531603": "DFB 'in' format UInt32 unsupported on Quasar",
    },
    "ttnn.typecast": {
        "08_1x1x32x8_f32_i-dram_725720": "Quasar typecast rejects UINT32/UINT16 output (typecast_device_op.cpp:129)",
        "09_1x1x1x32_f32_i-dram_b320b9": "Quasar typecast rejects UINT32/UINT16 output (typecast_device_op.cpp:129)",
        "15_1x1x32x8_u16_i-dram_f55890": "DFB 'in' format UInt16 unsupported on Quasar",
        "16_2x32x32_u16_hs-l1_2f9dcd": "DFB 'in' format UInt16 unsupported on Quasar",
        "17_1x1x32x32_u16_i-dram_f5f047": "DFB 'in' format UInt16 unsupported on Quasar",
        "18_2x16x16_u16_hs-l1_1eb72d": "DFB 'out' format UInt16 unsupported on Quasar",
        "19_1x1x32x32_u16_i-dram_f38565": "Quasar typecast rejects UINT32/UINT16 output (typecast_device_op.cpp:129)",
        "20_1x1x1x32_u32_i-dram_dfbab1": "DFB 'in' format UInt32 unsupported on Quasar",
        "21_1x1x1x32_u32_i-dram_f75976": "DFB 'in' format UInt32 unsupported on Quasar",
        "22_1x1x32x32_u32_i-dram_d42289": "DFB 'in' format UInt32 unsupported on Quasar",
        "24_1x1x1x32_f32_i-dram_644a5c": "Quasar typecast rejects UINT32/UINT16 output (typecast_device_op.cpp:129)",
        "26_1x1x1x32_u32_i-dram_be16a4": "DFB 'in' format UInt32 unsupported on Quasar",
        "29_1x1x1x32_f32_i-dram_7ea3e7": "Quasar typecast rejects UINT32/UINT16 output (typecast_device_op.cpp:129)",
        "31_1x1x32x32_u16_i-dram_a67fa9": "DFB 'in' format UInt16 unsupported on Quasar",
        "32_1x1x32x32_u16_i-dram_ee37cf": "Quasar typecast rejects UINT32/UINT16 output (typecast_device_op.cpp:129)",
        "33_1x1x1x32_u32_i-dram_dec2b2": "DFB 'in' format UInt32 unsupported on Quasar",
        "34_1x1x32x32_u32_i-dram_119156": "DFB 'in' format UInt32 unsupported on Quasar",
    },
    "ttnn.where": {
        "00_1x1x32x1_f32_i-dram_f33f03": "binary_ng gate rejects WHERE_TTS with a float32 subtile column broadcast (COL_A)",
        "01_32x32_bf16_i-dram_21322c": "binary_ng gate rejects WHERE_TTS with a bf16 subtile column broadcast (COL_B)",
        "06_1x1x16x1_u32_i-dram_a363aa": "DFB 'in' format UInt32 unsupported on Quasar",
    },
    "ttnn.conv2d": {
        "01_1x1x209x8_bf16_hs-l1_f963d4": "HEIGHT_SHARDED activation reuse (4x4 kernel) gives wrong output on Quasar (PCC ~0)",
        "08_1x1x112x32_bf16_hs-l1_6e25f5": "activation reuse: reader indices page 132 B > worst-case 128 B (conv2d_op_program_factory_common.cpp:347)",
        "17_1x18x8x16_bf16_i-dram_5ed93e": "Quasar tiled slice_write: width-unpadding (UNPAD_INPUT_WIDTH) path not ported",
        "19_1x2x64x16_bf16_i-dram_9c007d": "Quasar tiled slice_write: width-unpadding (UNPAD_INPUT_WIDTH) path not ported",
        "20_1x18x8x8_bf16_i-dram_fe6f71": "Quasar tiled slice_write: width-unpadding (UNPAD_INPUT_WIDTH) path not ported",
        "21_1x2x64x8_bf16_i-dram_92eebe": "Quasar tiled slice_write: width-unpadding (UNPAD_INPUT_WIDTH) path not ported",
        "29_1x2x64x16_bf16_i-dram_e62131": "Quasar tiled slice_write: width-unpadding (UNPAD_INPUT_WIDTH) path not ported",
        "31_1x2x64x16_bf16_i-dram_ba554c": "Quasar tiled slice_write: width-unpadding (UNPAD_INPUT_WIDTH) path not ported",
        "32_1x2x64x8_bf16_i-dram_578eaf": "Quasar tiled slice_write: width-unpadding (UNPAD_INPUT_WIDTH) path not ported",
        "33_1x2x64x8_bf16_i-dram_1fc152": "Quasar tiled slice_write: width-unpadding (UNPAD_INPUT_WIDTH) path not ported",
        "37_1x1x64x64_bf16_i-l1_5c3a16": "PCC 0.9889 < 0.99 on Quasar (conv2d, LoFi)",
        "40_1x1x64x64_bf16_hs-l1_7cb15f": "PCC 0.9889 < 0.99 on Quasar (conv2d, LoFi)",
        "41_1x1x64x64_bf16_bs-l1_bf7029": "PCC 0.9882 < 0.99 on Quasar (conv2d, LoFi)",
    },
    "ttnn.fill": {
        "04_19_u32_i-dram_6e29e3": "DFB 'in' format UInt32 unsupported on Quasar",
    },
    "ttnn.experimental.gdn.gdn_decode_step": {
        "00_1x1x772_bf16_i-l1_adb5b3": "DFB 'pidx_r' format UInt32 unsupported on Quasar",
    },
    "ttnn.transformer.paged_flash_multi_latent_attention_decode": {
        "01_1x4x16x512_bf16_i-dram_83dd62": "record incomplete: K cache and head_dim_v not captured (glm53 dsa.py:2281); TypeError at the call",
    },
    "ttnn.experimental.paged_fused_update_cache": {
        "03_8x1x64x128_mxfp8_i-dram_260eef": "DFB 'page_table' format UInt16 unsupported on Quasar",
    },
    "ttnn.plus_one": {
        "04_32_i32_hs-l1_163293": "Gen2 forbids self-looped DM DFB 'in0' (kernel 'reader')",
    },
    "ttnn.experimental.rotary_embedding": {
        "00_1x1x2x256_bf16_i-dram_59c0d0": "DFB 'untilized_cos' uses allow_instance_multi_binding (Gen1 only)",
    },
    "ttnn.slice": {
        "14_2x16x16_u16_hs-l1_a36df4": "DFB 'out' format UInt16 unsupported on Quasar",
    },
    "ttnn.softcap": {
        "*": "SOFTCAP is implemented for Blackhole only (unary_device_operation.cpp:264)",
    },
    "ttnn.sparse_matmul": {
        "05_1x2x32x64_mxfp8_i-dram_c1e77b": "MXFP8 sparse_matmul output is mostly non-finite (2750/4096) on Quasar",
    },
    "ttnn.transformer.sparse_sdpa": {
        "*": _BLACKHOLE_ONLY,
    },
    "ttnn.transformer.sparse_sdpa_msa": {
        "*": _BLACKHOLE_ONLY,
    },
    "ttnn.subtract": {
        "00_32x32_bf16_i-dram_9da836": "binary_ng gate rejects SUB with a ROW_MAJOR input and a scalar",
        "03_8_i32_i-dram_10f7e0": "binary_ng gate rejects SUB with an INT32 input and a scalar",
        "04_19_u32_i-dram_50ea45": "binary_ng gate rejects SUB with a UINT32 input and a scalar",
        "06_1x2_bf16_i-dram_d495ec": "binary_ng gate rejects SUB with ROW_MAJOR inputs",
        "08_1x1x1x1x32_bf16_i-dram_008423": "binary_ng gate rejects SUB with mixed bf16/float32 inputs",
        "11_1x1x2x2x32_bf16_i-dram_b04b97": "binary_ng gate rejects SUB with mixed bf16/float32 inputs (ROW_B broadcast)",
        "12_1x1x1x32_f32_i-dram_2329f8": "binary_ng gate rejects SUB with ROW_MAJOR float32 inputs (SCALAR_B broadcast)",
    },
    "ttnn.swiglu": {
        "00_1x2x1x64_bf16_i-dram_72239f": _DMK,
    },
}

XFAIL_SLOW_DISPATCH: dict[str, dict[str, str]] = {
    "ttnn.dram_prefetcher": {"*": "sub-device managers are unsupported with slow dispatch"},
}

SKIP_ON_SIM: dict[str, dict[str, str]] = {
    "ttnn.experimental.rotary_embedding_hf": {
        "01_1x1x2x32_bf16_hs-l1_11743e": (
            "simulator abort: tile_counter_check_pass PUSH_TILES may pass WAIT_FREE (TEN-4746: compute "
            "reserve_back/push_back on resident-shard DFBs with no pack; a dummy_pack fix hung)"
        )
    },
    "ttnn.where": {"05_1x1x1x1_f32_i-dram_9279b4": "simulator abort: check_unpack_formats in_fmt=5 out_fmt=0"},
    "ttnn.manual_seed": {"01_adb9c9": "simulator abort: tensix_cfg_wr32 reg=80, the PRNG is out of scope"},
    "ttnn.fold": {
        "00_1x3x4x8_bf16_hs-l1_b00bad": "simulator abort: rv64_rocc address generator (funct3=0 reg_index=26) in the "
        "quasar pad writer_pad_dims_rm_sharded kernel"
    },
}

HANG: dict[str, dict[str, str]] = {
    "ttnn.experimental.rotary_embedding_hf": {"00_1x1x1x64_bf16_i-dram_ddff33": "hangs on the simulator"},
    "ttnn.experimental.kda.sigmoid_gated_rms_norm": {"00_1x32x128_bf16_i-dram_b8da86": "hangs on the simulator"},
    "ttnn.transformer.paged_flash_multi_latent_attention_decode": {
        "00_1x1x32x576_bf16_hs-l1_01e9a3": "hangs on the simulator"
    },
    "ttnn.experimental.rotary_embedding": {"01_1x1x64x128_bf16_i-dram_6c4b52": "hangs on the simulator"},
    "ttnn.transformer.scaled_dot_product_attention_decode": {
        "02_1x1x4x128_bf16_hs-l1_9cbd7d": "hangs on the simulator",
        "03_1x1x16x128_bf16_hs-l1_0ad788": "hangs on the simulator",
        "04_1x1x8x128_bf16_hs-l1_156ebc": "hangs on the simulator",
        "05_1x1x8x64_bf16_hs-l1_16e4f6": "hangs on the simulator",
    },
    "ttnn.transformer.paged_scaled_dot_product_attention_decode": {
        "02_1x1x4x64_bf16_hs-l1_944c49": "hangs on the simulator",
        "03_1x1x16x64_bf16_hs-l1_f64da1": "hangs on the simulator",
        "05_1x1x4x512_bf16_hs-l1_31b0cf": "hangs on the simulator",
        "06_1x1x4x256_bf16_hs-l1_3ff8d4": "hangs on the simulator",
        "07_1x2x8x128_bf16_hs-l1_137f48": "hangs on the simulator",
        "09_1x1x8x64_bf16_hs-l1_c82b98": "hangs on the simulator",
        "10_1x1x8x64_bf16_hs-l1_0c88dc": "hangs on the simulator",
    },
}


def _lookup(table, op, case_id):
    entries = table.get(op) or {}
    return entries.get(case_id) or entries.get("*")


def _flag(name):
    return os.environ.get(name, "").strip().lower() not in ("", "0", "false", "no")


# The simulator aborts the process (UnimplementedFunctionality: check_unpack_formats in_fmt=8 out_fmt=8) when a
# compute kernel unpacks INT32. Seen on unary SFPU (fill, relu), tilize / to_layout, and typecast; untilize and the
# WH transpose unpack the same way. Matched on the kernel key so every such case is covered, not just the ones seen.
_SIM_INT32_UNPACK_FAMILIES = ("UnaryDeviceOperation", "Tilize", "Untilize", "Typecast", "TransposeWH")


def _input_dtypes(case):
    specs = list(case.get("args") or []) + list((case.get("kwargs") or {}).values())
    return {s.get("dtype") for s in specs if isinstance(s, dict) and s.get("k") == "t"}


def _sim_int32_unpack(case):
    if "INT32" not in _input_dtypes(case):
        return None
    key = repr(case.get("kernel_key"))
    if any(family in key for family in _SIM_INT32_UNPACK_FAMILIES):
        return "simulator abort: check_unpack_formats in_fmt=8 out_fmt=8 (INT32 unpack)"
    return None


_RUN_KNOWN_KINDS = ("hang", "sim", "xfail")


def _run_known():
    """Kinds of marks ``TIER1_OPS_RUN_KNOWN`` drops: ``1`` / ``all`` = every kind, or a comma list of
    ``hang``, ``sim`` (simulator-abort skips) and ``xfail``."""
    raw = os.environ.get("TIER1_OPS_RUN_KNOWN", "").strip().lower()
    if raw in ("", "0", "false", "no"):
        return frozenset()
    if raw in ("1", "all", "true", "yes"):
        return frozenset(_RUN_KNOWN_KINDS)
    kinds = frozenset(k.strip() for k in raw.split(",") if k.strip())
    unknown = kinds - set(_RUN_KNOWN_KINDS)
    if unknown:
        raise ValueError(f"TIER1_OPS_RUN_KNOWN: unknown kind(s) {sorted(unknown)}; use 1/all or {_RUN_KNOWN_KINDS}")
    return kinds


def marks_for(case):
    """pytest marks for one case: skip (hang / simulator abort) or non-strict xfail, or none."""
    op, case_id = case["op"], case["id"]
    run = _run_known()
    why = None if "hang" in run else _lookup(HANG, op, case_id)
    if why:
        return [pytest.mark.skip(reason=f"known hang: {why}")]
    on_sim = bool(os.environ.get("TT_METAL_SIMULATOR")) and "sim" not in run
    why = _lookup(SKIP_ON_SIM, op, case_id)
    if why and on_sim:
        return [pytest.mark.skip(reason=why)]
    # an explicit xfail is a recoverable failure seen before any kernel ran: it wins over the generic sim rule
    xfail = None if "xfail" in run else _lookup(XFAIL, op, case_id)
    if xfail is None and "xfail" not in run and _flag("TT_METAL_SLOW_DISPATCH_MODE"):
        xfail = _lookup(XFAIL_SLOW_DISPATCH, op, case_id)
    if xfail:
        return [pytest.mark.xfail(reason=f"Quasar: {xfail}", strict=False)]
    why = _sim_int32_unpack(case)
    if why and on_sim:
        return [pytest.mark.skip(reason=why)]
    return []
