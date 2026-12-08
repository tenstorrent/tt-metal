# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Optimal matmul and SDPA configurations for the MLA module, keyed by local sequence length
(per-device after SP sharding). SDPA configs sourced from op_unit_tests/test_ring_joint_mla.py.

utils/test_mla_matmuls.py is a hand-run harness for local development and perf measurement of
these matmuls; its program configs are copied from the 4096 entries below with per_core_M adjusted
for the 5k chunk, so retuning either side means updating the other.

Production local seq_len values:
  - 128k total / 8 SP devices = 16384 per device
  - 100k total / 8 SP devices = 12800 per device
  - 128k total / 32 SP devices = 4096 per device
  - 100k total / 32 SP devices = 3200 per device

A slot may hold a LIST of candidates when variants share a seq_len; ttMLA takes the first whose
gating tags match, so order is priority order, most specific first. The tags and their semantics
live with the checks in ``ttMLA._cfg_matches`` -- one of them is the per-device K, so an entry whose
tiling cannot divide a given model's K is skipped rather than applied to it.
"""

import ttnn

# Available core grid is 12x10, but due to di/dt and throttling problems, use 11x10 temporarily
COMPUTE_GRID = (11, 10)

# GLM-5.2 has the 64-head, q_lora_rank=2048 geometry. These tags keep
# its 640-token configs separate from Kimi and DeepSeek variants sharing the same slot.
_GLM_TAGS = {"num_heads": 64, "q_lora_rank": 2048, "chunked_only": True}
_GLM_INDEXER_TAGS = {"num_heads": 64, "q_lora_rank": 2048}
# Kimi-K3.1's indexer has GLM's 32 x 128 index heads, and in0_block_w 8 / 16 divide its wq_b K_t (48): GLM's tilings.
_K31_INDEXER_TAGS = {"num_heads": 96, "q_lora_rank": 1536}
# Mistral-Small-4 at 8x4. tp_factor keeps these off its PP=4 [8,1] stages, which hit the same 640-row
# slot at TP=1 where these tilings do not fit. fp32_dest_acc (set per entry, not a tag) selects ttMLA's
# fp32-dest compute config for that matmul: HiFi2, or the entry's math_fidelity (HiFi3 only).
# Kimi-K3 / K3.1 entries tuned at TP=4; at TP=2 they overflow the 11-column grid, so the default runs.
_K3_TAGS = {"num_heads": 96, "q_lora_rank": 1536, "tp_factor": 4, "chunked_only": True}
# K3.1 early-Q at TP=2 only: dense_head_cap_non_dsa=0 keeps non-DSA models (dense K3) on the default.
_K3_TP2_TAGS = {
    "num_heads": 96,
    "q_lora_rank": 1536,
    "tp_factor": 2,
    "chunked_only": True,
    "dense_head_cap_non_dsa": 0,
}
_MISTRAL4_TAGS = {"num_heads": 32, "q_lora_rank": 1024, "tp_factor": 4, "chunked_only": True}

MLA_MATMUL_CONFIG = {
    # tt_q @ q_b_proj_weight (after layernorm)
    "q_b_proj": {
        640: [
            {
                "num_heads": 64,
                "q_lora_rank": 1536,
                "chunked_only": True,
                "program_config": ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=3,
                    per_core_M=2,
                    per_core_N=9,
                    transpose_mcast=False,
                    fuse_batch=False,
                    fused_activation=None,
                ),
                "act_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat16,
            },
            # Kimi-K3 (96 heads): N widens 3072 -> 4608 per device (N_t 96 -> 144), so per_core_N
            # must cover 144 over 11 columns -> 14. K_t = 48, in0_block_w=8 divides it;
            # out_subblock_w=7 divides 14.
            {
                **_K3_TAGS,
                "program_config": ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=7,
                    per_core_M=2,
                    per_core_N=14,
                    transpose_mcast=False,
                    fuse_batch=False,
                    fused_activation=None,
                ),
                "act_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat16,
            },
            # Tuned at TP=4 (N_t 128 -> 11 columns); TP=2 doubles N_t past the 11-column grid.
            {
                **_GLM_TAGS,
                "tp_factor": 4,
                "program_config": ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=6,
                    per_core_M=2,
                    per_core_N=12,
                    transpose_mcast=False,
                    fuse_batch=False,
                    fused_activation=None,
                ),
                "act_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat16,
            },
            # Mistral-Small-4: same [640,1024]x[1024,1024] per-device shape as its q_a_proj. L1 both sides:
            # in0 is the q_a_layernorm output (act_mem_config), out feeds nlp_create_q_heads_split, which
            # pins DRAM itself. 12.1 us L1->L1 vs 16.8 DRAM->DRAM.
            {
                **_MISTRAL4_TAGS,
                "fp32_dest_acc": True,
                "program_config": ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=3,
                    per_core_M=2,
                    per_core_N=3,
                    transpose_mcast=False,
                    fuse_batch=False,
                    fused_activation=None,
                ),
                "act_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat16,
            },
        ],
        4096: {
            "program_config": ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=COMPUTE_GRID,
                in0_block_w=4,
                out_subblock_h=1,
                out_subblock_w=6,
                per_core_M=13,
                per_core_N=18,
                transpose_mcast=False,
                fuse_batch=False,
                fused_activation=None,
            ),
            "act_mem_config": ttnn.DRAM_MEMORY_CONFIG,
            "out_mem_config": ttnn.L1_MEMORY_CONFIG,
            "out_dtype": ttnn.bfloat16,
        },
        3200: {
            "program_config": ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=COMPUTE_GRID,
                in0_block_w=4,
                out_subblock_h=1,
                out_subblock_w=6,
                per_core_M=10,
                per_core_N=18,
                transpose_mcast=False,
                fuse_batch=False,
                fused_activation=None,
            ),
            "act_mem_config": ttnn.DRAM_MEMORY_CONFIG,
            "out_mem_config": ttnn.L1_MEMORY_CONFIG,
            "out_dtype": ttnn.bfloat16,
        },
    },
    # tt_q_nope @ wkv_b1_weight
    "wkv_b1": {
        640: [
            {
                "num_heads": 64,
                "q_lora_rank": 1536,
                "chunked_only": True,
                "program_config": ttnn.MatmulMultiCoreReuseProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=2,
                    out_subblock_h=2,
                    out_subblock_w=4,
                    per_core_M=4,
                    per_core_N=16,
                ),
                "act_mem_config": ttnn.DRAM_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat16,
            },
            # Kimi-K3 (96 heads): batch = H_loc goes 16 -> 24. MatmulMultiCoreReuse spreads
            # batch * (M_t/per_core_M) * (N_t/per_core_N) blocks over cores, so K2.6's per_core_M=4
            # would ask for 24 * (20/4) = 120 blocks on a 110-core grid; per_core_M=5 gives 96.
            {
                **_K3_TAGS,
                "program_config": ttnn.MatmulMultiCoreReuseProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=2,
                    out_subblock_h=1,
                    out_subblock_w=8,
                    per_core_M=5,
                    per_core_N=16,
                ),
                "act_mem_config": ttnn.DRAM_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat16,
            },
            # Kimi-K3.1 early-Q at TP=2: one head x 10 row tiles per core -> 96 blocks on 110 cores.
            {
                **_K3_TP2_TAGS,
                "program_config": ttnn.MatmulMultiCoreReuseProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=2,
                    out_subblock_h=1,
                    out_subblock_w=8,
                    per_core_M=10,
                    per_core_N=16,
                ),
                "act_mem_config": ttnn.DRAM_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat16,
            },
            {
                **_GLM_TAGS,
                "program_config": ttnn.MatmulMultiCoreReuseProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=6,
                    out_subblock_h=1,
                    out_subblock_w=8,
                    per_core_M=5,
                    per_core_N=16,
                ),
                "act_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat16,
            },
            # Mistral-Small-4: batch 8 heads, Mt 20, Kt 2, Nt 8 (kv_lora_rank 256) -> 80 blocks. The 1D
            # batched fallback leaves heads unsplit on 20 cores: 16.8 us vs 41.3, bit-identical error.
            # DRAM out: the concat after it inherits in0's placement and feeds ring_mla, which needs DRAM.
            {
                **_MISTRAL4_TAGS,
                "program_config": ttnn.MatmulMultiCoreReuseProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=2,
                    out_subblock_h=2,
                    out_subblock_w=4,
                    per_core_M=2,
                    per_core_N=8,
                ),
                "act_mem_config": ttnn.DRAM_MEMORY_CONFIG,
                "out_mem_config": ttnn.DRAM_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat16,
            },
        ],
        4096: {
            "program_config": ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=COMPUTE_GRID,
                in0_block_w=4,
                out_subblock_h=1,
                out_subblock_w=8,
                per_core_M=2,
                per_core_N=16,
                fuse_batch=False,
                mcast_in0=False,
            ),
            "act_mem_config": ttnn.DRAM_MEMORY_CONFIG,
            "out_mem_config": ttnn.L1_MEMORY_CONFIG,
            "out_dtype": ttnn.bfloat16,
        },
        3200: {
            "program_config": ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=COMPUTE_GRID,
                in0_block_w=4,
                out_subblock_h=1,
                out_subblock_w=8,
                per_core_M=1,
                per_core_N=16,
                fuse_batch=False,
                mcast_in0=False,
            ),
            "act_mem_config": ttnn.L1_MEMORY_CONFIG,
            "out_mem_config": ttnn.L1_MEMORY_CONFIG,
            "out_dtype": ttnn.bfloat16,
        },
    },
    # hidden_states @ kv_a_proj_with_mqa_weight
    "kv_a_proj_with_mqa": {
        640: [
            # Kimi-K2.x: bf16 dest at ibw=14 passes per chunk but loses KV-cache PCC at depth (see the K3 entry).
            {
                "num_heads": 64,
                "q_lora_rank": 1536,
                "chunked_only": True,
                "program_config": ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=14,
                    out_subblock_h=2,
                    out_subblock_w=1,
                    per_core_M=2,
                    per_core_N=2,
                    transpose_mcast=False,
                    fuse_batch=False,
                    fused_activation=None,
                ),
                "act_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat16,
            },
            # Kimi-K3 / K3.1: fp32 dest + HiFi3 PINNED FOR ACCURACY (feeds the KV cache, so |y| bias compounds
            # with depth); unbiased at the bf16 floor, 16 us vs 40 us for the old bf16 ibw=1 pin.
            # Guard: test_kimi_k3_mla_reference.py::test_k3_accuracy_pinned_blocking.
            {
                # No tp_factor tag: ibw=14 divides K_t at TP 1/2/4/8 (224/112/56/28).
                "num_heads": 96,
                "q_lora_rank": 1536,
                "chunked_only": True,
                "fp32_dest_acc": True,
                "math_fidelity": ttnn.MathFidelity.HiFi3,
                "program_config": ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=14,
                    out_subblock_h=2,
                    out_subblock_w=2,
                    per_core_M=2,
                    per_core_N=2,
                    transpose_mcast=False,
                    fuse_batch=False,
                    fused_activation=None,
                ),
                "act_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat16,
            },
            {
                **_GLM_TAGS,
                "program_config": ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=2,
                    per_core_M=2,
                    per_core_N=2,
                    transpose_mcast=False,
                    fuse_batch=False,
                    fused_activation=None,
                ),
                "act_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat16,
            },
            # Mistral-Small-4: [640,1024]x[1024,320] per device, one N tile per core on a 10x10 grid.
            # 12.5 us vs 29.3 default, rel. err 0.44% vs 0.86%. Output is forced to DRAM by _kv_stem.
            {
                **_MISTRAL4_TAGS,
                "fp32_dest_acc": True,
                "program_config": ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=(10, 10),
                    in0_block_w=8,
                    out_subblock_h=2,
                    out_subblock_w=1,
                    per_core_M=2,
                    per_core_N=1,
                    transpose_mcast=False,
                    fuse_batch=False,
                    fused_activation=None,
                ),
                "act_mem_config": ttnn.DRAM_MEMORY_CONFIG,
                "out_mem_config": ttnn.DRAM_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat16,
            },
        ],
        4096: {
            "program_config": ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=COMPUTE_GRID,
                in0_block_w=8,
                out_subblock_h=1,
                out_subblock_w=2,
                per_core_M=13,
                per_core_N=2,
                transpose_mcast=False,
                fuse_batch=False,
                fused_activation=None,
            ),
            "act_mem_config": ttnn.L1_MEMORY_CONFIG,
            "out_mem_config": ttnn.DRAM_MEMORY_CONFIG,
            "out_dtype": ttnn.bfloat16,
        },
        3200: {
            "program_config": ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=COMPUTE_GRID,
                in0_block_w=8,
                out_subblock_h=2,
                out_subblock_w=2,
                per_core_M=10,
                per_core_N=2,
                transpose_mcast=False,
                fuse_batch=False,
                fused_activation=None,
            ),
            "act_mem_config": ttnn.L1_MEMORY_CONFIG,
            "out_mem_config": ttnn.DRAM_MEMORY_CONFIG,
            "out_dtype": ttnn.bfloat16,
        },
    },
    # tt_v_latent_post_repeat @ wkv_b2_weight
    "wkv_b2": {
        640: [
            {
                "num_heads": 64,
                "q_lora_rank": 1536,
                "chunked_only": True,
                "program_config": ttnn.MatmulMultiCoreReuseProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=2,
                    out_subblock_h=4,
                    out_subblock_w=1,
                    per_core_M=4,
                    per_core_N=4,
                ),
                "act_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat8_b,
            },
            # Kimi-K3 (96 heads): same batch increase as wkv_b1.
            {
                **_K3_TAGS,
                "program_config": ttnn.MatmulMultiCoreReuseProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=2,
                    out_subblock_h=1,
                    out_subblock_w=4,
                    per_core_M=5,
                    per_core_N=4,
                ),
                "act_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat8_b,
            },
            {
                **_GLM_TAGS,
                "program_config": ttnn.MatmulMultiCoreReuseProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=2,
                    out_subblock_h=1,
                    out_subblock_w=8,
                    per_core_M=5,
                    per_core_N=8,
                ),
                "act_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat8_b,
            },
            # Mistral-Small-4: batch 8, Mt 20, Kt 8, Nt 4 -> 80 blocks (fallback: 20 cores).
            # 17.7 us vs 38.9, rel. err 0.81% vs 1.67% (bfp8 out).
            {
                **_MISTRAL4_TAGS,
                "fp32_dest_acc": True,
                "program_config": ttnn.MatmulMultiCoreReuseProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=4,
                    per_core_M=2,
                    per_core_N=4,
                ),
                "act_mem_config": ttnn.DRAM_MEMORY_CONFIG,
                "out_mem_config": ttnn.DRAM_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat8_b,
            },
        ],
        4096: {
            "program_config": ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=COMPUTE_GRID,
                in0_block_w=8,
                out_subblock_h=2,
                out_subblock_w=4,
                per_core_M=2,
                per_core_N=4,
                fuse_batch=False,
                fused_activation=None,
                mcast_in0=False,
            ),
            "act_mem_config": ttnn.L1_MEMORY_CONFIG,
            "out_mem_config": ttnn.DRAM_MEMORY_CONFIG,
            "out_dtype": ttnn.bfloat8_b,
        },
        3200: {
            "program_config": ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=COMPUTE_GRID,
                in0_block_w=16,
                out_subblock_h=1,
                out_subblock_w=4,
                per_core_M=1,
                per_core_N=4,
                fuse_batch=False,
                fused_activation=None,
                mcast_in0=False,
            ),
            "act_mem_config": ttnn.L1_MEMORY_CONFIG,
            "out_mem_config": ttnn.DRAM_MEMORY_CONFIG,
            "out_dtype": ttnn.bfloat8_b,
        },
    },
    # GLM DSA indexer: Q is TP-sequence-sharded before projection (chunk / (SP * TP) rows per chip, 160 at the tuned chunk).
    # The 640-row entries remain useful for larger chunks / smaller TP and the unchanged K stem (k_hadamard).
    "indexer.wq_b": {
        160: [
            {
                **_GLM_INDEXER_TAGS,
                # M=5 tiles, N=128 tiles: multicast the whole M slab across 64 N-parallel cores.
                # QB traced sweep: ~31 us vs ~60 us auto and ~48 us for the best tested 2D config.
                "program_config": ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=16,
                    out_subblock_h=1,
                    out_subblock_w=2,
                    per_core_M=5,
                    per_core_N=2,
                    fuse_batch=True,
                    mcast_in0=True,
                ),
                "act_mem_config": ttnn.DRAM_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat16,
            },
            {
                **_K31_INDEXER_TAGS,
                "program_config": ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=16,
                    out_subblock_h=1,
                    out_subblock_w=2,
                    per_core_M=5,
                    per_core_N=2,
                    fuse_batch=True,
                    mcast_in0=True,
                ),
                "act_mem_config": ttnn.DRAM_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat16,
            },
        ],
        640: [
            {
                **_GLM_INDEXER_TAGS,
                "program_config": ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=6,
                    per_core_M=2,
                    per_core_N=12,
                    transpose_mcast=False,
                    fuse_batch=False,
                    fused_activation=None,
                ),
                "act_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat16,
            },
            {
                **_K31_INDEXER_TAGS,
                "program_config": ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=6,
                    per_core_M=2,
                    per_core_N=12,
                    transpose_mcast=False,
                    fuse_batch=False,
                    fused_activation=None,
                ),
                "act_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_mem_config": ttnn.L1_MEMORY_CONFIG,
                "out_dtype": ttnn.bfloat16,
            },
        ],
    },
    "indexer.k_hadamard": {
        640: [
            {
                **_GLM_INDEXER_TAGS,
                "program_config": ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=4,
                    out_subblock_h=2,
                    out_subblock_w=1,
                    per_core_M=2,
                    per_core_N=1,
                    transpose_mcast=False,
                    fuse_batch=False,
                    fused_activation=None,
                ),
            },
        ],
    },
    "indexer.q_hadamard": {
        160: [
            {
                **_GLM_INDEXER_TAGS,
                # Fuse 32 heads × 5 query tiles over 80 cores; broadcast the common H128 transform.
                # QB traced sweep: ~9 us vs ~94 us auto for BF16 input / BFP8 output.
                "program_config": ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=2,
                    out_subblock_h=2,
                    out_subblock_w=4,
                    per_core_M=2,
                    per_core_N=4,
                    fuse_batch=True,
                    mcast_in0=False,
                ),
            },
        ],
        640: [
            {
                **_GLM_INDEXER_TAGS,
                "program_config": ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=COMPUTE_GRID,
                    in0_block_w=2,
                    out_subblock_h=2,
                    out_subblock_w=4,
                    per_core_M=8,
                    per_core_N=4,
                    fuse_batch=True,
                    mcast_in0=False,
                ),
            },
        ],
    },
    # Kimi-K3 output gate: all-gathered hidden @ g_proj_weight, sigmoid fused. K = 7168 (K_t 224),
    # N = 12288/tp = 3072 (N_t 96 -> per_core_N=9 over 11 columns). ttMLA keys off this fused_activation
    # (_gate_sigmoid_fused) to decide whether to apply a standalone sigmoid, so removing it is safe but
    # adding a second sigmoid elsewhere would double-apply. SIGMOID needs both params: VecMode::RC (=4)
    # and approx (0 = accurate). L1 out: identical tile count and core fill to o_proj, which measured
    # 118.0 us against g_proj's 136.6 with DRAM out -- placement only, so free accuracy-wise.
    "g_proj": {
        640: {
            **_K3_TAGS,
            "program_config": ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=COMPUTE_GRID,
                in0_block_w=8,
                out_subblock_h=2,
                out_subblock_w=3,
                per_core_M=2,
                per_core_N=9,
                transpose_mcast=False,
                fuse_batch=False,
                fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID, 4.0, 0.0),
            ),
            "act_mem_config": ttnn.DRAM_MEMORY_CONFIG,
            "out_mem_config": ttnn.L1_MEMORY_CONFIG,
            "out_dtype": ttnn.bfloat16,
        },
    },
}

# Kimi-K3 output gate fused with its TP all-gather (all_gather_minimal_matmul_async, gathering K): the same
# sigmoid(hidden @ g_proj) as the g_proj entry above, on the grid beside the fabric-mux column. Measured on Galaxy 8x4
# (K = 7168 gathered from 1792 per chip, N = 3072): 170.8 us device against 230.9 for the gather + g_proj. K blocks of
# 14 tiles beat 8 (173.0) and 28 (174.3); fp32 dest costs ~7 us over bf16 and tightens the result against an fp32
# golden (PCC 0.99999 vs 0.99993, max abs error 0.008 vs 0.028 for the unfused gate). On a 4x4 stage (TP over a line)
# the gather dominates: ~295 us against 315.
MLA_AGMM_CONFIG = {
    "g_proj": {
        640: {
            **_K3_TAGS,
            "config": {
                "M_block_size": 2,
                "K_block_size": 14,
                "N_block_size": 9,
                "subblock_h": 1,
                "subblock_w": 3,
                "compute_with_storage_grid_size": COMPUTE_GRID,
            },
            "fused_activation": ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID, 4.0, 0.0),
            "fp32_dest_acc": True,
            "out_mem_config": ttnn.L1_MEMORY_CONFIG,
            "out_dtype": ttnn.bfloat16,
        },
    },
}


# The chunked-prefill 5k-chunk candidates, shared by every SP that splits a 5120 chunk (see 640 / 1280).
_CHUNKED_5K_SDPA = [
    {
        "q_chunk_size": 32,
        "k_chunk_size": 640,
        "num_heads": None,
        "dense_head_cap_non_dsa": 64,
        "chunked_only": True,
    },
    {
        "q_chunk_size": 32,
        "k_chunk_size": 640,
        "num_heads": 96,
        "chunked_only": True,
    },
]


MLA_SDPA_CONFIG = {
    # Tuned for the Galaxy balanced MLA PCC path. The 8x4 max-sl cases hit the issue #45521 fallback.
    # 128k total seq_len → 16384 per device on 8x4
    16384: {
        "q_chunk_size": 128,
        "k_chunk_size": 320,
    },
    # 100k total seq_len → 12800 per device on 8x4
    12800: {
        "q_chunk_size": 160,
        "k_chunk_size": 320,
    },
    # 128k total seq_len → 4096 per device on 32x4, or scaled 2x4
    4096: {
        "q_chunk_size": 128,
        "k_chunk_size": 320,
    },
    # 100k total seq_len → 3200 per device on 32x4, or scaled 2x4
    3200: {
        "q_chunk_size": 160,
        "k_chunk_size": 320,
    },
    # 5k total seq_len → 640 per device on 8x4 (SP=8), 1280 on a 4x4 prefill stage (SP=4).
    # Two candidates (first tag match wins, see ttMLA._select_cfg):
    #   1. the original catch-all, kept exactly as-is, with its empirical non-DSA head cap;
    #   2. Kimi-K3 at 96 heads, which the cap would otherwise send to the k=32 default.
    # K3 carries NO cap because it was measured, not assumed: test_ring_mla_chunked_accuracy
    # [kimi_k3-q32-k{32,128,256,512,640}] all pass at 24 heads/device with zero L1 OOM, and the
    # final-chunk PCC goes 0.99590 (k=32) → 0.99919 (128) → 0.99936 (256) → 0.99937 (512) →
    # 0.99938 (640). So the fallback to k=32 was costing ~0.0035 PCC and protecting nothing here.
    # (The cap's stated "L1 scales with head count" rationale does not hold — see
    # ttMLA._get_sdpa_program_config.) Accuracy saturates by k=256; 640 matches K2.6's validated
    # tiling.
    #
    # Also confirmed through the model path at 8 SP, which is the stronger check: the chunked-prefill
    # test resolves this K3 candidate (the catch-all is rejected by its cap at 96 heads) and runs
    # k_chunk=640 at 24 heads/device over 56320 tokens with no L1 OOM. Note the sweep test itself
    # cannot corroborate that on a wider mesh -- it forces FABRIC_1D_RING, which does not map beyond
    # 2 SP for any variant (K2.6's case fails identically), so the sweep is small-mesh-only.
    640: _CHUNKED_5K_SDPA,
    # SP=4 keeps the SP=8 tiling (k=640, two k-chunks per slab): at the k=32 default ring_mla's output
    # scale drifts with every prior chunk, on SP=4 and SP=8 alike, and fails the chunked-prefill gate.
    1280: _CHUNKED_5K_SDPA,
}


def _glm_tuned_entry(weight_name: str, seq_len_local: int) -> dict:
    """The GLM-5.3 (64 heads, q_lora_rank 2048) candidate in an existing slot."""
    slot = MLA_MATMUL_CONFIG[weight_name][seq_len_local]
    candidates = slot if isinstance(slot, list) else [slot]
    return next(c for c in candidates if c.get("num_heads") == 64 and c.get("q_lora_rank") == 2048)


def _mm2d(in0_block_w, out_subblock_h, out_subblock_w, per_core_M, per_core_N):
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=COMPUTE_GRID,
        in0_block_w=in0_block_w,
        out_subblock_h=out_subblock_h,
        out_subblock_w=out_subblock_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        transpose_mcast=False,
        fuse_batch=False,
        fused_activation=None,
    )


def _mm_batched(in0_block_w, out_subblock_h, out_subblock_w, per_core_M, per_core_N):
    return ttnn.MatmulMultiCoreReuseProgramConfig(
        compute_with_storage_grid_size=COMPUTE_GRID,
        in0_block_w=in0_block_w,
        out_subblock_h=out_subblock_h,
        out_subblock_w=out_subblock_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
    )


def _mm1d(in0_block_w, out_subblock_h, out_subblock_w, per_core_M, per_core_N, mcast_in0):
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=COMPUTE_GRID,
        in0_block_w=in0_block_w,
        out_subblock_h=out_subblock_h,
        out_subblock_w=out_subblock_w,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        fuse_batch=True,
        mcast_in0=mcast_in0,
    )


# GLM-5.3 at PREFILL_CHUNK_SIZE 4096 and 2048 (SP=8 x TP=4): 512 / 256 rows per chip for the MLA stem and the
# indexer K stem, 128 / 64 for the TP-split indexer Q stem. Each entry is the GLM tuning at 640 / 160 rows with
# its tiling refitted to the smaller M; tags, memory configs and output dtypes are copied from that entry.
# Without them these shapes fall back to TTNN's auto configs, which measured 2-12x slower per matmul. A sweep of
# in0_block_w, subblocks, per_core_N and 1D/2D variants around each kept them, except wq_b's narrower K block.
# Per-chip device time of the seven matmuls (Blackhole 8x4, warm sparse layer): 4096 484 -> 197 us,
# 2048 434 -> 168 us; the GLM 640-row ones are 213 us.
_GLM_SMALL_CHUNK_PROGRAMS = {
    # (weight, tuned slot it derives from, new slot): program config
    ("q_b_proj", 640, 512): _mm2d(8, 1, 6, 2, 12),
    ("q_b_proj", 640, 256): _mm2d(8, 1, 6, 1, 12),
    ("wkv_b1", 640, 512): _mm_batched(6, 1, 8, 4, 16),
    ("wkv_b1", 640, 256): _mm_batched(6, 1, 8, 2, 16),
    ("kv_a_proj_with_mqa", 640, 512): _mm2d(8, 2, 1, 2, 2),
    ("kv_a_proj_with_mqa", 640, 256): _mm2d(8, 1, 2, 1, 2),
    ("wkv_b2", 640, 512): _mm_batched(2, 1, 8, 4, 8),
    ("wkv_b2", 640, 256): _mm_batched(2, 1, 8, 2, 8),
    ("indexer.k_hadamard", 640, 512): _mm2d(4, 2, 1, 2, 1),
    ("indexer.k_hadamard", 640, 256): _mm2d(4, 1, 1, 1, 1),
    ("indexer.wq_b", 160, 128): _mm1d(8, 1, 2, 4, 2, mcast_in0=True),
    ("indexer.wq_b", 160, 64): _mm1d(4, 1, 2, 2, 2, mcast_in0=True),
    ("indexer.q_hadamard", 160, 128): _mm1d(2, 2, 4, 2, 4, mcast_in0=False),
    ("indexer.q_hadamard", 160, 64): _mm1d(2, 1, 4, 1, 4, mcast_in0=False),
}

for (_weight, _tuned_slot, _slot), _program in _GLM_SMALL_CHUNK_PROGRAMS.items():
    _existing = MLA_MATMUL_CONFIG[_weight].get(_slot)
    _existing = [] if _existing is None else (_existing if isinstance(_existing, list) else [_existing])
    # First: GLM's tags are its own, so it cannot shadow another model's entry in the same slot.
    MLA_MATMUL_CONFIG[_weight][_slot] = [
        {**_glm_tuned_entry(_weight, _tuned_slot), "program_config": _program},
        *_existing,
    ]


def get_matmul_config(weight_name: str, seq_len_local: int) -> dict | list | None:
    """Raw matmul entry for a given weight and local sequence length (per-device).

    Returns None if there is no entry. **A slot may hold a LIST of candidates** (one per model
    flavour sharing this seq_len — e.g. Kimi-K2.7 and Kimi-K3 both at 640), and this accessor does
    NOT apply the gating tags. ``ttMLA`` deliberately reads the dicts directly and resolves through
    ``_select_cfg`` / ``_cfg_matches``, which is the only place that knows the live model's head
    count, q_lora_rank and chunked mode. Any new caller should do the same rather than assume the
    return value is a single usable config.
    """
    return MLA_MATMUL_CONFIG.get(weight_name, {}).get(seq_len_local)


def get_sdpa_config(seq_len_local: int) -> dict | list | None:
    """Raw SDPA entry for a given local sequence length (per-device).

    Returns None if there is no entry. May be a list of candidates and does not apply the gating
    tags — see ``get_matmul_config``.
    """
    return MLA_SDPA_CONFIG.get(seq_len_local)


# DSA lightning-indexer scoring config, keyed by resident index-head count (index_n_heads). The
# indexer runs indexer_score with head_group_size=0, so ALL index heads stay on-chip and the key
# chunk is L1-bound, scaling ~1/heads. Values are measured per-model optima on Blackhole.
# DeepSeek is flat at 64. GLM's fused ring path uses five-tile block-cyclic runs, so KC=10 avoids
# splitting a run across work units while remaining fast at both 55K and 512K prefixes. The 320 value
# is L1-validated for the fused 32-head Ring Indexer; revalidate L1 before reusing it in a classic path.
# fp32 DEST accumulation (index_score_fp32_dest_acc) doubles the op's qk staging buffer (k_chunk/32 * heads tiles)
# and accumulator, and the q and gate-weight buffers scale with q_chunk_size, so its L1-bound key chunk is keyed by
# q_chunk_size too. At 32 heads with bfloat8_b q/K, 256 (q_chunk 32) and 192 (q_chunk 64) are the largest that fit,
# measured on Blackhole with 1,460,160 B of L1 free for CBs: q_chunk 32 needs 1,425,408 B at 256 and 1,577,472 B at 288;
# q_chunk 64 needs 1,325,984 B at 192 and 1,478,144 B at 224 (refused sizes from the op's message, fitting sizes by
# the same CB sum).
DSA_INDEXER_CONFIG: dict[int, dict] = {
    64: {"k_chunk_size": 64},  # DeepSeek V3.2
    # GLM 5.2; fp32 by q_chunk_size: Mistral Large 4
    32: {"k_chunk_size": 320, "k_chunk_size_fp32_dest_acc": {32: 256, 64: 192}},
}


def get_indexer_key_chunk(index_n_heads: int, *, fp32_dest_acc: bool = False, q_chunk_size: int | None = None) -> int:
    """Indexer_score k_chunk_size for a resident index-head count, with the score op's DEST at bf16 or, when
    ``fp32_dest_acc``, at fp32 for the given ``q_chunk_size`` (required then: the fp32 buffers that bound the key
    chunk scale with it; the bf16 values fit at every q_chunk_size the indexer uses). Raises on an unmapped head
    count, accumulation or q chunk: k_chunk is L1-bound and a too-large value OOMs, so a new model must be swept
    (largest L1-safe k_chunk) and added to DSA_INDEXER_CONFIG rather than silently defaulted."""
    entry = DSA_INDEXER_CONFIG.get(index_n_heads, {})
    if fp32_dest_acc:
        if q_chunk_size is None:
            raise ValueError("get_indexer_key_chunk: fp32_dest_acc needs q_chunk_size (its L1 bound depends on it)")
        key = f"k_chunk_size_fp32_dest_acc[q_chunk_size={q_chunk_size}]"
        chunk = entry.get("k_chunk_size_fp32_dest_acc", {}).get(q_chunk_size)
    else:
        key = "k_chunk_size"
        chunk = entry.get(key)
    if chunk is None:
        raise KeyError(
            f"No DSA indexer {key} tuned for index_n_heads={index_n_heads}; sweep the largest "
            f"L1-safe k_chunk and add it to DSA_INDEXER_CONFIG (tuned: {DSA_INDEXER_CONFIG})."
        )
    return chunk
