// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Shared MoE-gate compute blocks. Included by both moe_grouped_topk and moe_hash_gate compute
// kernels so the activation / normalize / scale (and top-k) stages live in exactly one place.
// Follows the same cross-op kernel-header pattern as reduction/topk/.../topk_common_funcs.hpp.

#pragma once

// REDUCE_OP / REDUCE_DIM must be defined before including the reduce compute API (it reads them at
// preprocessor time to select the reduce kernel variant).
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_COL

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/topk.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "ttnn/operations/reduction/topk/device/kernels/compute/topk_common_funcs.hpp"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/compute/moe_gate_sqrt_softplus.h"

// Gate-only fused sqrt(softplus(x)) + bias SFPU pass (fp32-accurate softplus). Only Blackhole ships it;
// elsewhere activate_add_bias_tile keeps the stock softplus / sqrt / add sequence. Gated on the arch, as
// the Compute API header is, so a missing header breaks the Blackhole build instead of silently falling
// back to the stock bf16 softplus.
#if defined(ARCH_BLACKHOLE)
#define MOE_GATE_FUSED_SQRT_SOFTPLUS 1
#endif

namespace blocks {
// Router affinity activations applied to the raw gate logits.
constexpr uint32_t SCORE_FUNC_SIGMOID = 0;       // DeepSeek-V3 / Kimi
constexpr uint32_t SCORE_FUNC_SQRTSOFTPLUS = 1;  // DeepSeek-V4: sqrt(softplus(x))

// The gate always sorts largest-first on fp32 keys and never uses fused (bf16 + u16) keys. Both stable
// engines take their tie polarity from this one direction.
constexpr bool GATE_TOPK_DESCENDING = true;
constexpr bool GATE_TOPK_FUSED = false;
constexpr ckernel::TopkTieOrder GATE_TOPK_TIE_ORDER =
    ckernel::topk_tie_order_from_global_direction(GATE_TOPK_DESCENDING);

// Stable engines: the comparator (STABLE_SORT) works on any key. The rank-tag engine (RANK_STAMPED)
// stamps a GATE_TAG_BITS-wide chain-position tag into the low mantissa bits of each fp32 key and lets
// the plain network order ties. The keys are full fp32, so the stamp clears the tag field first and
// they compare at 23 - GATE_TAG_BITS = 17 mantissa bits.
// It sorts stable-by-index only where candidates arrive in index order: the
// single-group expert top-k and the group-score sort (column == group id), not the grouped path's
// final top-k, whose winning-group tiles arrive in group-sum order. Everything else keeps the comparator.
constexpr uint32_t GATE_TAG_BITS = 6;
static_assert((1u << GATE_TAG_BITS) >= 64, "a two-tile chain (ranks 0..63) must fit the tag field");

// The gate's TopK primitives in one place: stable_sort selects stable mode, rank_tag its engine
// (rank tags, else the comparator). Every call site below goes through these.
template <bool stable_sort, bool rank_tag>
constexpr bool gate_comparator_stable() {
    static_assert(!rank_tag || stable_sort, "rank_tag is a stable-mode engine choice");
    return stable_sort && !rank_tag;
}

// tag_bits is a rank-stamped-only parameter; the other engines take the default.
template <bool rank_tag>
constexpr uint32_t gate_tag_bits() {
    return rank_tag ? GATE_TAG_BITS : 16;
}

template <bool rank_tag>
ALWI void gate_topk_init() {
    ckernel::topk_tile_init<GATE_TOPK_FUSED, rank_tag, gate_tag_bits<rank_tag>()>();
}

template <bool stable_sort, bool rank_tag>
ALWI void gate_topk_local_sort(uint32_t idst, bool ascending, int end_phase) {
    ckernel::topk_local_sort<
        gate_comparator_stable<stable_sort, rank_tag>(),
        DST_ACCUM_MODE,
        GATE_TOPK_FUSED,
        rank_tag,
        GATE_TOPK_TIE_ORDER>(idst, (int)ascending, end_phase);
}

template <bool stable_sort, bool rank_tag>
ALWI void gate_topk_merge(uint32_t idst, int m_iter, int k) {
    ckernel::topk_merge<
        /*idir=*/false,
        gate_comparator_stable<stable_sort, rank_tag>(),
        DST_ACCUM_MODE,
        GATE_TOPK_FUSED,
        rank_tag,
        GATE_TOPK_TIE_ORDER,
        gate_tag_bits<rank_tag>()>(idst, m_iter, k);
}

template <bool stable_sort, bool rank_tag>
ALWI void gate_topk_rebuild(uint32_t idst, bool ascending, int m_iter, int k, int logk, int skip_second) {
    ckernel::topk_rebuild<
        gate_comparator_stable<stable_sort, rank_tag>(),
        DST_ACCUM_MODE,
        GATE_TOPK_FUSED,
        rank_tag,
        GATE_TOPK_TIE_ORDER>(idst, ascending, m_iter, k, logk, skip_second);
}

// The selected router affinity activation, in place over DEST tile idst, with the stock SFPU ops.
template <uint32_t score_func>
ALWI void activate_tile(uint32_t idst) {
    if constexpr (score_func == SCORE_FUNC_SQRTSOFTPLUS) {
        // sqrt(softplus(x)) with beta=1, threshold=20 (matches torch.nn.functional.softplus defaults).
        constexpr uint32_t const_1_fp32 = 0x3F800000;   // 1.0f -> beta and beta_reciprocal
        constexpr uint32_t const_20_fp32 = 0x41A00000;  // 20.0f -> threshold
        softplus_tile_init();
        softplus_tile(idst, const_1_fp32, const_1_fp32, const_20_fp32);
        sqrt_tile_init();
        sqrt_tile(idst);
    } else {
        sigmoid_tile_init();
        sigmoid_tile(idst);
    }
}

// Init for activate_add_bias_tile, once per pass rather than per tile. Only the fused SFPU routine has
// one: copy_init / copy_tile program ADDR_MOD_0/2/3 and leave its ADDR_MOD_7, SFPU config and sqrt
// constants alone. The stock sequence re-inits every op per tile (softplus and sqrt share registers).
template <uint32_t score_func>
ALWI void activate_add_bias_init() {
#ifdef MOE_GATE_FUSED_SQRT_SOFTPLUS
    if constexpr (score_func == SCORE_FUNC_SQRTSOFTPLUS) {
        moe_gate_sqrt_softplus_add_bias_tile_init();
    }
#endif
}

// Activation over DEST tile idst_score and score + bias over idst_key (which holds the bias). The bias
// add runs on the SFPU in full fp32. sqrt(softplus) on Blackhole: one fused pass with an fp32-accurate
// softplus (see the LLK header).
template <uint32_t score_func>
ALWI void activate_add_bias_tile(uint32_t idst_score, uint32_t idst_key) {
#ifdef MOE_GATE_FUSED_SQRT_SOFTPLUS
    if constexpr (score_func == SCORE_FUNC_SQRTSOFTPLUS) {
        moe_gate_sqrt_softplus_add_bias_tile(idst_score, idst_key);
        return;
    }
#endif
    activate_tile<score_func>(idst_score);
    add_binary_tile_init();
    add_binary_tile(idst_score, idst_key, idst_key);
}

// Applies the selected router affinity activation to each logits tile. The output CB (historically
// "sigmoid" scores) holds the unbiased activated scores that the writer later gathers for the weights.
template <uint32_t score_func, typename InScoresDFB, typename ActivatedScoresDFB>
ALWI void apply_score_func(InScoresDFB& cb_in_scores, ActivatedScoresDFB& cb_activated_scores, uint32_t width_tiles) {
    const uint32_t cb_in_scores_id = cb_in_scores.get_id();
    const uint32_t cb_activated_scores_id = cb_activated_scores.get_id();
    for (uint32_t width_tile = 0; width_tile < width_tiles; width_tile++) {
        cb_in_scores.wait_front(1);
        tile_regs_acquire();
        // Reconfigure the unpacker for float32 input (a prior top-k iteration may have left it on UInt16).
        reconfig_data_format_srca(cb_in_scores_id);
        // copy tile from scores cb to destination register 0
        copy_init(cb_in_scores_id);
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(cb_in_scores_id, 0, 0);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        activate_tile<score_func>(0);
        tile_regs_commit();
        cb_in_scores.pop_front(1);

        cb_activated_scores.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(cb_activated_scores_id);
        pack_tile(0, cb_activated_scores_id);
        tile_regs_release();
        cb_activated_scores.push_back(1);
    }
}

// Activation and bias add in one pass, read straight from the raw (bf16 or fp32) input CBs: bf16 is
// exact through SrcA and fp32 inputs are UnpackToDestFp32, so DEST holds the exact logits and bias, and
// no fp32 upcast pass is needed. The bias add runs on the SFPU in full fp32 (the FPU add would read the
// activation through SrcA as TF32 first). Packs the unbiased activated scores (gathered later for the
// weights) and the biased sort keys.
template <
    uint32_t score_func,
    bool dump_biased = false,
    typename InScoresDFB,
    typename InBiasDFB,
    typename ActivatedScoresDFB,
    typename BiasedScoresDFB,
    typename BiasedDumpDFB>
ALWI void apply_score_func_add_bias(
    InScoresDFB& cb_in_scores,
    InBiasDFB& cb_in_bias,
    ActivatedScoresDFB& cb_activated_scores,
    BiasedScoresDFB& cb_biased_scores,
    uint32_t width_tiles,
    BiasedDumpDFB& cb_biased_dump) {
    const uint32_t cb_in_scores_id = cb_in_scores.get_id();
    const uint32_t cb_in_bias_id = cb_in_bias.get_id();
    const uint32_t cb_activated_scores_id = cb_activated_scores.get_id();
    const uint32_t cb_biased_scores_id = cb_biased_scores.get_id();
    const uint32_t cb_biased_dump_id = cb_biased_dump.get_id();
    // DEST tiles: the logits, overwritten by the activated score, and the bias, overwritten by the key.
    constexpr uint32_t dst_score = 0;
    constexpr uint32_t dst_key = 1;
    activate_add_bias_init<score_func>();
    for (uint32_t width_tile = 0; width_tile < width_tiles; width_tile++) {
        cb_in_scores.wait_front(1);
        cb_in_bias.wait_front(1);
        tile_regs_acquire();
        // Reconfigure the unpacker for the input (a prior top-k iteration may have left it on UInt16).
        reconfig_data_format_srca(cb_in_scores_id);
        copy_init(cb_in_scores_id);
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(cb_in_scores_id, 0, dst_score);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        reconfig_data_format_srca(cb_in_scores_id, cb_in_bias_id);
        copy_init(cb_in_bias_id);
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(cb_in_bias_id, 0, dst_key);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        activate_add_bias_tile<score_func>(dst_score, dst_key);
        tile_regs_commit();
        cb_in_scores.pop_front(1);
        cb_in_bias.pop_front(1);

        cb_activated_scores.reserve_back(1);
        cb_biased_scores.reserve_back(1);
        if constexpr (dump_biased) {
            cb_biased_dump.reserve_back(1);
        }
        tile_regs_wait();
        pack_reconfig_data_format(cb_activated_scores_id);
        pack_tile(dst_score, cb_activated_scores_id);
        pack_tile(dst_key, cb_biased_scores_id);
        if constexpr (dump_biased) {
            pack_tile(dst_key, cb_biased_dump_id);
        }
        tile_regs_release();
        cb_activated_scores.push_back(1);
        cb_biased_scores.push_back(1);
        if constexpr (dump_biased) {
            cb_biased_dump.push_back(1);
        }
    }
}

template <
    bool stable_sort = false,
    typename BiasedScoresDFB,
    typename ExpertIndexTemplateDFB,
    typename SortedGroupScoresDFB,
    typename SortedExpertIndicesTempDFB>
ALWI void process_and_sort_tiles(
    BiasedScoresDFB& cb_biased_scores,
    ExpertIndexTemplateDFB& cb_expert_index_template,
    SortedGroupScoresDFB& cb_sorted_group_scores,
    SortedExpertIndicesTempDFB& cb_sorted_expert_indices_temp,
    uint32_t Wt,
    bool switch_dir,
    bool ascending,
    int end_phase) {
    const uint32_t cb_biased_scores_id = cb_biased_scores.get_id();
    const uint32_t cb_expert_index_template_id = cb_expert_index_template.get_id();
    const uint32_t cb_sorted_group_scores_id = cb_sorted_group_scores.get_id();
    const uint32_t cb_sorted_expert_indices_temp_id = cb_sorted_expert_indices_temp.get_id();
    topk_tile_init();
    // streaming in input and index tiles to transpose and bitonic local sort them, two tiles at a time
    cb_expert_index_template.wait_front(Wt);
    cb_biased_scores.wait_front(Wt);
    for (uint32_t wt = 0; wt < Wt; wt += 2) {
        tile_regs_acquire();
        // transpose and unpack into dest regs
        reconfig_data_format_srca(cb_biased_scores_id);
        transpose_init(cb_biased_scores_id);
        transpose_tile(cb_biased_scores_id, wt, 0);
        transpose_tile(cb_biased_scores_id, wt + 1, 1);

        // transpose and unpack into dest regs
        reconfig_data_format_srca(cb_expert_index_template_id);
        transpose_init(cb_expert_index_template_id);
        transpose_tile(cb_expert_index_template_id, wt, 2);
        transpose_tile(cb_expert_index_template_id, wt + 1, 3);

        // llk_topk_sort -> inplace
        if constexpr (stable_sort) {
            ckernel::topk_canonicalize_negzero_values(0);
        }
        gate_topk_local_sort<stable_sort, /*rank_tag=*/false>(0 /*idst*/, ascending, end_phase);

        // pack sorted score tiles
        pack_reconfig_data_format(cb_sorted_group_scores_id);
        cb_sorted_group_scores.reserve_back(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sorted_group_scores_id);
        cb_sorted_group_scores.push_back(1);

        cb_sorted_group_scores.reserve_back(1);
        pack_tile(1, cb_sorted_group_scores_id);
        cb_sorted_group_scores.push_back(1);

        // pack sorted index tiles
        pack_reconfig_data_format(cb_sorted_expert_indices_temp_id);
        cb_sorted_expert_indices_temp.reserve_back(1);
        pack_tile(2, cb_sorted_expert_indices_temp_id);
        cb_sorted_expert_indices_temp.push_back(1);

        cb_sorted_expert_indices_temp.reserve_back(1);
        pack_tile(3, cb_sorted_expert_indices_temp_id);
        cb_sorted_expert_indices_temp.push_back(1);

        cb_sorted_expert_indices_temp.wait_front(2);
        cb_sorted_expert_indices_temp.pop_front(2);

        tile_regs_release();
        ascending = switch_dir ? !ascending : ascending;
    }
}

// Sums the top summed_experts_per_group rows of each group in full fp32: the top tiles are unpacked
// straight to DEST (cb_top_experts_per_group is UnpackToDestFp32) and summed on the SFPU in index order,
// not with an FPU add, whose SrcA/SrcB loads would truncate each summand to TF32.
template <typename TopExpertsPerGroupDFB, typename GroupSummedScoresDFB>
ALWI void sum_top_experts_per_group(
    TopExpertsPerGroupDFB& cb_top_experts_per_group,
    GroupSummedScoresDFB& cb_group_summed_scores,
    uint32_t summed_experts_per_group) {
    const uint32_t cb_top_experts_per_group_id = cb_top_experts_per_group.get_id();
    const uint32_t cb_group_summed_scores_id = cb_group_summed_scores.get_id();
    // DEST tiles: the running sum and the next summand.
    constexpr uint32_t dst_sum = 0;
    constexpr uint32_t dst_summand = 1;
    cb_top_experts_per_group.wait_front(summed_experts_per_group);

    cb_group_summed_scores.reserve_back(1);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_top_experts_per_group_id);
    copy_init(cb_top_experts_per_group_id);
    tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
    copy_tile(cb_top_experts_per_group_id, 0, dst_sum);
    tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
    for (uint32_t i = 1; i < summed_experts_per_group; i++) {
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(cb_top_experts_per_group_id, i, dst_summand);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        add_binary_tile_init();
        add_binary_tile(dst_sum, dst_summand, dst_sum);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_group_summed_scores_id);
    pack_tile(dst_sum, cb_group_summed_scores_id);
    tile_regs_release();

    cb_group_summed_scores.push_back(1);
    cb_top_experts_per_group.pop_front(summed_experts_per_group);
}

// rank_tag: the rank-tag stable engine is valid here because column j of the summed-scores tile is group j.
template <
    bool stable_sort = false,
    bool rank_tag = false,
    typename GroupSummedScoresDFB,
    typename GroupIndexTemplateDFB,
    typename SortedGroupOrderDFB>
ALWI void topk_group_scores(
    GroupSummedScoresDFB& cb_group_summed_scores,
    GroupIndexTemplateDFB& cb_group_index_template,
    SortedGroupOrderDFB& cb_sorted_group_order,
    bool switch_dir,
    bool ascending,
    int log_topk_groups) {
    const uint32_t cb_group_summed_scores_id = cb_group_summed_scores.get_id();
    const uint32_t cb_group_index_template_id = cb_group_index_template.get_id();
    const uint32_t cb_sorted_group_order_id = cb_sorted_group_order.get_id();
    gate_topk_init<rank_tag>();
    cb_sorted_group_order.reserve_back(1);

    // Sort single input and index tile that have already ben transposed.
    tile_regs_acquire();
    // local sort into k groups
    cb_group_summed_scores.wait_front(1);
    cb_group_index_template.wait_front(1);

    // copy scores tiles to dest reg 0 and index tiles to dest reg 2
    copy_init(cb_group_summed_scores_id);
    tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
    copy_tile(cb_group_summed_scores_id, 0, 0);
    tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
    reconfig_data_format_srca(cb_group_summed_scores_id, cb_group_index_template_id);
    copy_init(cb_group_index_template_id);
    tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
    copy_tile(cb_group_index_template_id, 0, 2);
    tile_regs_return<DstClient::MATH, DstClient::UNPACK>();

    // llk_topk_sort -> inplace
    if constexpr (rank_tag) {
        // Only tile 0 holds data. The stamp also folds -0.0 into +0.0.
        ckernel::topk_stamp_tile_rank_range<GATE_TOPK_DESCENDING, GATE_TAG_BITS>(
            0 /*idst*/, 0 /*dst_tile_index*/, 0 /*rank_base*/);
    } else if constexpr (gate_comparator_stable<stable_sort, rank_tag>()) {
        ckernel::topk_canonicalize_negzero_values(0);
    }
    gate_topk_local_sort<stable_sort, rank_tag>(0 /*idst*/, ascending, log_topk_groups);
    ckernel::topk_finalize_uint16_indices(2);

    tile_regs_commit();
    tile_regs_wait();
    // pack index tile into cb_sorted_group_order
    pack_reconfig_data_format(cb_sorted_group_order_id);
    pack_tile(2, cb_sorted_group_order_id);
    cb_group_summed_scores.pop_front(1);
    // don't pop group indices as it gets reused for the next tile heights
    tile_regs_release();

    cb_sorted_group_order.push_back(1);
}

template <uint32_t input_cb_index, uint32_t output_cb_index, typename InputDFB, typename OutputDFB>
ALWI void transpose_and_pack(InputDFB& input_cb, OutputDFB& output_cb, const uint32_t tiles) {
    reconfig_data_format_srca(input_cb_index);
    transpose_init(input_cb_index);
    pack_reconfig_data_format(output_cb_index);
    for (uint32_t i = 0; i < tiles; i++) {
        tile_regs_acquire();
        input_cb.wait_front(1);
        transpose_tile(input_cb_index, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        output_cb.reserve_back(1);

        pack_tile(0, output_cb_index);
        tile_regs_release();
        output_cb.push_back(1);

        input_cb.pop_front(1);
    }
}

// topk and normalize_scores stay out of line, as they were before they took DFB references: inlined into the
// per-row loop, the same change cost deepseek_grouped_gate about 6% device time.
// rank_tag: the rank-tag stable engine is valid only when tile j holds indices above every index in
// tiles 0..j-1 (single-group expert top-k: yes; the sum-ordered winning groups of the grouped path: no).
template <
    bool stable_sort = false,
    bool indices_pretransposed = false,
    bool rank_tag = false,
    uint32_t cb_winning_group_scores_id,
    uint32_t cb_winning_group_indices_id,
    uint32_t cb_final_indices_transposed_id,
    uint32_t cb_out_indices_id,
    typename WinningGroupScoresDFB,
    typename WinningGroupIndicesDFB,
    typename FinalIndicesTransposedDFB,
    typename OutIndicesDFB>
__attribute__((noinline)) void topk(
    WinningGroupScoresDFB& cb_winning_group_scores,
    WinningGroupIndicesDFB& cb_winning_group_indices,
    FinalIndicesTransposedDFB& cb_final_indices_transposed,
    OutIndicesDFB& cb_out_indices,
    const uint32_t tiles,
    const uint32_t log_tiles,
    const uint32_t k) {
    bool switch_dir = (k == 64);
    bool ascending = false;
    int end_phase = (tiles <= 2) ? log_tiles - 1 : 5;

    gate_topk_init<rank_tag>();
    tile_regs_acquire();
    cb_winning_group_scores.wait_front(tiles);
    cb_winning_group_indices.wait_front(tiles);
    // local sort first two tiles:

    // transpose and unpack into dest regs
    reconfig_data_format_srca(cb_winning_group_scores_id);
    transpose_init(cb_winning_group_scores_id);
    transpose_tile(cb_winning_group_scores_id, 0, 0);
    transpose_tile(cb_winning_group_scores_id, 1, 1);

    // transpose and unpack into dest regs
    reconfig_data_format_srca(cb_winning_group_indices_id);
    if constexpr (indices_pretransposed) {
        copy_init(cb_winning_group_indices_id);
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(cb_winning_group_indices_id, 0, 2);
        copy_tile(cb_winning_group_indices_id, 1, 3);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
    } else {
        transpose_init(cb_winning_group_indices_id);
        transpose_tile(cb_winning_group_indices_id, 0, 2);
        transpose_tile(cb_winning_group_indices_id, 1, 3);
    }
    // llk_topk_sort -> inplace
    if constexpr (rank_tag) {
        // Both tiles are fresh: positions 0..63. The stamp also folds -0.0 into +0.0.
        ckernel::topk_stamp_local_positions<GATE_TOPK_DESCENDING, GATE_TAG_BITS>(0 /*idst*/);
    } else if constexpr (gate_comparator_stable<stable_sort, rank_tag>()) {
        ckernel::topk_canonicalize_negzero_values(0);
    }
    gate_topk_local_sort<stable_sort, rank_tag>(0 /*idst*/, ascending, 4 /*end_phase*/);
    gate_topk_merge<stable_sort, rank_tag>(0 /*idst*/, 0 /*m_iter*/, 32 /*k*/);

    // Use insertion sort; discard lower half and keep upper half
    // Compare upper half with the next tile; insert into correct position
    for (uint32_t j = 2; j < tiles; j++) {
        reconfig_data_format_srca(cb_winning_group_scores_id);
        transpose_init(cb_winning_group_scores_id);
        transpose_tile(cb_winning_group_scores_id, j, 1);

        reconfig_data_format_srca(cb_winning_group_indices_id);
        if constexpr (indices_pretransposed) {
            copy_init(cb_winning_group_indices_id);
            tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
            copy_tile(cb_winning_group_indices_id, j, 3);
            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        } else {
            transpose_init(cb_winning_group_indices_id);
            transpose_tile(cb_winning_group_indices_id, j, 3);
        }

        if constexpr (rank_tag) {
            // The kept tile 0 was re-tagged by the previous merge; only the fresh tile 1 needs stamping.
            ckernel::topk_stamp_tile_rank_range<GATE_TOPK_DESCENDING, GATE_TAG_BITS>(
                0 /*idst*/, 1 /*dst_tile_index*/, 32 /*rank_base*/);
        } else if constexpr (gate_comparator_stable<stable_sort, rank_tag>()) {
            ckernel::topk_canonicalize_negzero_values(0);
        }
        gate_topk_local_sort<stable_sort, rank_tag>(0 /*idst*/, ascending, 4 /*end_phase*/);
        gate_topk_merge<stable_sort, rank_tag>(0 /*idst*/, 0 /*m_iter*/, 32 /*k*/);
    }
    gate_topk_rebuild<stable_sort, rank_tag>(
        0 /*idst*/, ascending, 0 /*m_iter*/, 32 /*k*/, 5 /*logk*/, true /*skip_second*/);
    ckernel::topk_finalize_uint16_indices(2);
    tile_regs_commit();
    tile_regs_wait();
    cb_final_indices_transposed.reserve_back(1);
    pack_reconfig_data_format(cb_final_indices_transposed_id);
    pack_tile(2, cb_final_indices_transposed_id);
    tile_regs_release();
    cb_final_indices_transposed.push_back(1);

    transpose_and_pack<cb_final_indices_transposed_id, cb_out_indices_id>(
        cb_final_indices_transposed, cb_out_indices, 1);

    cb_winning_group_scores.pop_front(tiles);
    cb_winning_group_indices.pop_front(tiles);
}

template <
    uint32_t cb_gathered_sigmoid_id,
    uint32_t cb_reduce_ones_scalar_id,
    uint32_t cb_reduce_intermediate_id,
    uint32_t cb_reciprocal_sums_id,
    uint32_t cb_epsilon_scalar_id,
    uint32_t cb_normalized_scores_id,
    typename GatheredSigmoidDFB,
    typename ReduceOnesScalarDFB,
    typename ReduceIntermediateDFB,
    typename ReciprocalSumsDFB,
    typename EpsilonScalarDFB,
    typename NormalizedScoresDFB>
__attribute__((noinline)) void normalize_scores(
    GatheredSigmoidDFB& cb_gathered_sigmoid,
    ReduceOnesScalarDFB& cb_reduce_ones_scalar,
    ReduceIntermediateDFB& cb_reduce_intermediate,
    ReciprocalSumsDFB& cb_reciprocal_sums,
    EpsilonScalarDFB& cb_epsilon_scalar,
    NormalizedScoresDFB& cb_normalized_scores) {
    reconfig_data_format(cb_reduce_ones_scalar_id, cb_gathered_sigmoid_id);
    pack_reconfig_data_format(cb_normalized_scores_id);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(
        cb_gathered_sigmoid_id, cb_reduce_ones_scalar_id, cb_reduce_intermediate_id);

    cb_gathered_sigmoid.wait_front(1);
    cb_reduce_ones_scalar.wait_front(1);

    // 1. Sum row (experts) to get row vector of sums [1, 32]
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_gathered_sigmoid_id, cb_reduce_ones_scalar_id, 0, 0, 0);
    tile_regs_commit();
    reduce_uninit();

    // 2. Pack sums to intermediate to add epsilon
    tile_regs_wait();
    cb_reduce_intermediate.reserve_back(1);
    pack_reconfig_data_format(cb_reduce_intermediate_id);
    pack_tile(0, cb_reduce_intermediate_id);
    tile_regs_release();
    cb_reduce_intermediate.push_back(1);
    // 3. Add epsilon
    tile_regs_acquire();
    cb_epsilon_scalar.wait_front(1);
    cb_reduce_intermediate.wait_front(1);

    reconfig_data_format(cb_reduce_intermediate_id, cb_epsilon_scalar_id);
    pack_reconfig_data_format(cb_reciprocal_sums_id);

    add_bcast_scalar_init(cb_reduce_intermediate_id, cb_epsilon_scalar_id);
    add_tiles_bcast<BroadcastType::SCALAR>(cb_reduce_intermediate_id, cb_epsilon_scalar_id, 0, 0, 0);

    // 4. Recip
    recip_tile_init();
    recip_tile(0);
    tile_regs_commit();

    cb_reduce_intermediate.pop_front(1);

    // 5. Pack reciprocals
    tile_regs_wait();
    cb_reciprocal_sums.reserve_back(1);
    pack_tile(0, cb_reciprocal_sums_id);
    cb_reciprocal_sums.push_back(1);
    tile_regs_release();

    // 6. Broadcast multiply
    tile_regs_acquire();
    cb_reciprocal_sums.wait_front(1);
    mul_bcast_cols_init(cb_gathered_sigmoid_id, cb_reciprocal_sums_id);
    mul_tiles_bcast<BroadcastType::COL>(
        cb_gathered_sigmoid_id, cb_reciprocal_sums_id, 0, 0, 0);  // tile *= 1/(sum_col(tile))
    tile_regs_commit();
    cb_reciprocal_sums.pop_front(1);
    cb_gathered_sigmoid.pop_front(1);

    tile_regs_wait();
    cb_normalized_scores.reserve_back(1);
    pack_reconfig_data_format(cb_normalized_scores_id);
    pack_tile(0, cb_normalized_scores_id);
    cb_normalized_scores.push_back(1);
    tile_regs_release();
}

template <typename NormalizedScoresDFB, typename RouteScaleScalarDFB, typename OutWeightsDFB>
ALWI void scale(
    NormalizedScoresDFB& cb_normalized_scores,
    RouteScaleScalarDFB& cb_route_scale_scalar,
    OutWeightsDFB& cb_out_weights) {
    const uint32_t cb_normalized_scores_id = cb_normalized_scores.get_id();
    const uint32_t cb_route_scale_scalar_id = cb_route_scale_scalar.get_id();
    const uint32_t cb_out_weights_id = cb_out_weights.get_id();
    cb_normalized_scores.wait_front(1);
    cb_route_scale_scalar.wait_front(1);
    mul_bcast_scalar_init(cb_normalized_scores_id, cb_route_scale_scalar_id);

    tile_regs_acquire();

    mul_tiles_bcast<BroadcastType::SCALAR>(cb_normalized_scores_id, cb_route_scale_scalar_id, 0, 0, 0);
    tile_regs_commit();

    cb_out_weights.reserve_back(1);
    tile_regs_wait();
    pack_reconfig_data_format(cb_out_weights_id);
    pack_tile(0, cb_out_weights_id);
    cb_out_weights.push_back(1);
    tile_regs_release();

    cb_normalized_scores.pop_front(1);
}

}  // namespace blocks
