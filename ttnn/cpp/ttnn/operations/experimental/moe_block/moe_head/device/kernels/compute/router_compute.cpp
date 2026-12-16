// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The router cores' compute kernel: the logits' TP partials summed, the scores (sigmoid, or sqrt(softplus)) + bias, the
// top-K on the SFPU, then the routing rows (router_common.hpp routing_rows; also the dispatch prep's route words,
// router_common.hpp route_words).
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/row_block.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/router_common.hpp"

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/cb_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/topk.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_binary_sfpu.h"
// (ROUTER_SQRTSOFTPLUS stays a define: it selects the SFPU headers included, and goes with the LLK's INP_FLOAT32)
#ifdef ROUTER_SQRTSOFTPLUS
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/sqrt.h"
#endif
#ifdef ROUTER_SOFTMAX
#include "api/compute/eltwise_unary/exp.h"
#endif
#include "api/debug/kernel_profiler.hpp"

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/routing_placement.hpp"
// Named compile-time args (head_router_program.cpp, the router's compute kernel)
constexpr bool owner_down = get_named_compile_time_arg_val(moe_head_owner::enabled) != 0;
namespace names = moe_head_named_args;
// (score tiles a token column: router candidates / 32)
constexpr uint32_t expert_tiles = get_named_compile_time_arg_val(names::kExpertTiles);
constexpr uint32_t logits_prefix_tiles = get_named_compile_time_arg_val(names::kLogitsPrefixTiles);
// (the chips summing a logits partial each)
constexpr uint32_t tp_size = get_named_compile_time_arg_val(names::kTpSize);
constexpr uint32_t top_k = get_named_compile_time_arg_val(names::kTopK);
// (router iterations: my row tile of each, router_row_tiles_per_iteration router cores a row block's rows; 1: one)
constexpr uint32_t router_iterations = get_named_compile_time_arg_val(names::kRouterIterations);
constexpr bool iterating = router_iterations > 1;
constexpr uint32_t router_row_tiles_per_iteration = get_named_compile_time_arg_val(names::kRouterRowTilesPerIteration);
// (a padded forward: an all-padding row tile computes no sums, top-K, rows or route words)
constexpr bool padded_chunk = get_named_compile_time_arg_val(names::kPaddedChunk) != 0;
constexpr uint32_t router_math_sync_offset = get_named_compile_time_arg_val(names::kRouterMathSyncOffset);
constexpr uint32_t router_score_stride = get_named_compile_time_arg_val(names::kRouterScoreStride);

// Circular buffers (head_program_common.hpp RouterCb)
constexpr uint32_t cb_logits = 2;          // fp32 logits^T, local partials and activated scores
constexpr uint32_t cb_arrivals = 3;        // the other chips' logits partials, a block per arrival slot
constexpr uint32_t cb_bias = 5;            // the score bias^T
constexpr uint32_t cb_scores = 6;          // the biased scores' top-K keys
constexpr uint32_t cb_pack_to_unpack = 8;  // a one-page sync: what PACK wrote is in L1 before UNPACK reads it
constexpr uint32_t cb_best = 9;            // the top-K keys of every token column
constexpr uint32_t cb_expert_index = 11;   // the expert ids (uint16), a tile per score tile
constexpr uint32_t cb_ready = 12;          // the reader's page: the partials are in; this chip's index, TP position
// (the top-K keys: the expert id in the score's low mantissa bits - as many as the ids need)
constexpr uint32_t expert_id_bits_mask = routing_rows::id_bits_mask_of(expert_tiles);

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// A 32x32 tile occupies 64 rows of 16 lanes in DEST.
constexpr uint32_t kRouterVectorsPerTile = 64 / SFP_DESTREG_STRIDE;

// Keep each vector in the SFPU until all staged TP partials have been
// added in arrival order. Only the final FP32 sum goes back to DEST.
template <uint32_t count>
inline void sum_router_partials() {
    // One 16x16 face per unrolled group of eight 32-lane vectors.
#pragma GCC unroll 8
    for (uint32_t vector = 0; vector < kRouterVectorsPerTile; ++vector) {
        sfpi::vFloat sum = sfpi::dst_reg[0];
        for (uint32_t i = 1; i <= count; ++i) {
            sfpi::vFloat partial = sfpi::dst_reg[i * kRouterVectorsPerTile];
            sum += partial;
        }
        sfpi::dst_reg[0] = sum;
        sfpi::dst_reg++;
    }
}

// Read both tiles as raw words. The score is in DEST 1 and the expert
// ID in DEST 3. Replace only the low mantissa bits reserved for the ID.
template <uint32_t id_mask>
inline void router_topk_key() {
    TOPK_SFPENCC_ALL_LANES_ON();
    const sfpi::vUInt id_bits = id_mask;
    const sfpi::vUInt score_bits = ~id_bits;
#pragma GCC unroll 8
    for (uint32_t vector = 0; vector < kRouterVectorsPerTile; ++vector) {
        sfpi::vUInt score = sfpi::dst_reg[0].mode<sfpi::DataLayout::U32>();
        sfpi::vUInt id = sfpi::dst_reg[2 * kRouterVectorsPerTile].mode<sfpi::DataLayout::U32>();
        sfpi::dst_reg[0].mode<sfpi::DataLayout::U32>() = (score & score_bits) | (id & id_bits);
        sfpi::dst_reg++;
    }
}
// For the unfolded router the ID is the expert row. Add the bias and
// construct the key in one pass, leaving the unmodified score in tile 0.
template <uint32_t id_mask>
inline void router_biased_key(uint32_t tile) {
    // The lane supplies bits 0-1, the vector supplies bits 2-4, and the tile
    // supplies the remaining bits. No generated ID extends into the score.
    static_assert(expert_tiles * 32 <= id_mask + 1);
    TOPK_SFPENCC_ALL_LANES_ON();
    const sfpi::vUInt id_bits = id_mask;
    const sfpi::vUInt score_bits = ~id_bits;
    const sfpi::vUInt row = sfpi::as<sfpi::vUInt>(sfpi::vConstTileId >> 4) + tile * 32u;
#pragma GCC unroll 8
    for (uint32_t vector = 0; vector < kRouterVectorsPerTile; ++vector) {
        sfpi::vFloat weight = sfpi::dst_reg[0];
        sfpi::vFloat bias = sfpi::dst_reg[2 * kRouterVectorsPerTile];
        sfpi::vUInt score = sfpi::as<sfpi::vUInt>(weight + bias);
        sfpi::vUInt id = row + (vector / 16 * 16 + vector % 8 / 2 * 4);
        sfpi::dst_reg[kRouterVectorsPerTile].mode<sfpi::DataLayout::U32>() = (score & score_bits) | id;
        sfpi::dst_reg++;
    }
}

template <uint32_t tile>
inline void router_max_against() {
    constexpr uint32_t offset = tile * 32;
    TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::INT32, ADDR_MOD_7, offset);
    TTI_SFPLOAD(p_sfpu::LREG5, InstrModLoadStore::INT32, ADDR_MOD_7, offset + 4);
    TTI_SFPLOAD(p_sfpu::LREG6, InstrModLoadStore::INT32, ADDR_MOD_7, offset + 8);
    TTI_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::INT32, ADDR_MOD_7, offset + 12);
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG4, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG7, p_sfpswap::ALL_ROWS_MAX);
}
// Merge two runs of 16 in registers, then fold the running winners
// from DEST tile 2. Only the last pair must return to DEST tile 0.
inline void router_join16(bool fold, bool last) {
    bool init = true;
    for (uint32_t half = 0; half < 2; half++) {
        for (uint32_t parity = 0; parity < 2; parity++) {
            uint32_t offset = half * 16 + parity * 2;
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
            set_dst_write_addr(offset);
            bitonic_topk_load16<true, true>(4, 8);
            router_max_against<1>();
            bitonic_topk_ph3_st4_to_1<false, true>(false, init, 8);
            bitonic_topk_store16<true, false, true>(4, 8);
            set_dst_write_addr(offset + 64);
            bitonic_topk_load16<true, true>(4, 8);
            router_max_against<1>();
            bitonic_topk_ph3_st4_to_1<false, true>(true, init, 8);
            set_dst_write_addr(offset);
            router_max_against<0>();
            bitonic_topk_ph3_st4_to_1<false, true>(fold, init, 8);
            if (fold) {
                router_max_against<4>();
                bitonic_topk_ph3_st4_to_1<false, true>(false, init, 8);
            }
            set_dst_write_addr(offset + (last ? 0 : 128));
            bitonic_topk_store16<true, false, true>(4, 8);
        }
    }
    topk_replay_init = 0;
}
}  // namespace ckernel::sfpu
#endif

// DEST tile 0 holds the running sum. The other three FP32 tiles are
// available for remote partials until we need the bias and expert IDs.
template <uint32_t remaining>
ALWI void add_router_partials(const uint32_t* offsets, uint32_t tile) {
    constexpr uint32_t count = std::min(remaining, uint32_t{3});
    if constexpr (!owner_down) {
        copy_init(cb_arrivals);
    }
    for (uint32_t i = 0; i < count; ++i) {
        copy_tile(cb_arrivals, offsets[i] + tile, 1 + i);
    }
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::sum_router_partials<count>, 0, VectorMode::RC_custom)));
    if constexpr (remaining > count) {
        add_router_partials<remaining - count>(offsets + count, tile);
    }
}

// DEST tile idst's top-K keys (router_topk_key; its id tile at idst + 2). No compute API packs an id into an fp32
// score's low mantissa bits (ttnn.topk's fused keys are bf16-width), so this hand-written SFPU kernel goes through the
// LLK's unary SFPU launcher - wrapped once here, compute-API style
template <uint32_t id_mask>
ALWI void router_topk_key_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::router_topk_key<id_mask>, idst, VectorMode::RC_custom)));
}

// The top-K calls on fused keys (the id in the key: no id tiles; not comparator-stable - each key holds a distinct
// id), the compute API's topk_* with the template arguments fixed (as deepseek's moe_gate_common_compute.hpp)
constexpr auto kTieOrder = ckernel::TopkTieOrder::Unset;
ALWI void key_topk_init() { topk_tile_init</*fused*/ true, /*rank_stamped*/ false>(); }
ALWI void key_local_sort(uint32_t idst, int idir, int end_phase) {
    topk_local_sort</*stable_sort*/ false, DST_ACCUM_MODE, /*fused*/ true, /*rank_stamped*/ false, kTieOrder>(
        idst, idir, end_phase);
}
template <bool idir = false>
ALWI void key_merge(uint32_t idst, int m_iter, int k) {
    topk_merge<idir, /*stable_sort*/ false, DST_ACCUM_MODE, /*fused*/ true, /*rank_stamped*/ false, kTieOrder>(
        idst, m_iter, k);
}
ALWI void key_rebuild(uint32_t idst, bool idir, int m_iter, int k, int logk, int skip_second) {
    topk_rebuild</*stable_sort*/ false, DST_ACCUM_MODE, /*fused*/ true, /*rank_stamped*/ false, kTieOrder>(
        idst, idir, m_iter, k, logk, skip_second);
}

#ifdef ROUTER_SQRTSOFTPLUS
// softplus(x) = log(1 + exp(beta x)) / beta, or x once beta x > threshold (torch.nn.functional.softplus's defaults);
// softplus_tile takes beta, 1 / beta and the threshold as fp32 bits
constexpr float kSoftplusBeta = 1.0f, kSoftplusThreshold = 20.0f;
constexpr uint32_t kSoftplusBetaBits = __builtin_bit_cast(uint32_t, kSoftplusBeta),
                   kSoftplusBetaReciprocalBits = __builtin_bit_cast(uint32_t, 1.0f / kSoftplusBeta),
                   kSoftplusThresholdBits = __builtin_bit_cast(uint32_t, kSoftplusThreshold);
#endif

// Expert tiles are transposed. Each column represents a token. The runtime
// arguments start with one arrival slot per remote source in reduction order.
constexpr uint32_t remote_sources = tp_size - 1;
struct RouterComputeArgs {
    const volatile tt_l1_ptr uint32_t* arrival_order;
    uint32_t done_words;         // [+0] the top-K's done words (router_common.hpp router_done_words)
    uint32_t best_page_l1;       // [+1] the cb_best page
    uint32_t rows_l1;            // [+2] the joint routing rows
    uint32_t scale_bits;         // [+3] the route scale's fp32 bits
    uint32_t logits_l1;          // [+4] cb_logits' base for the partials and the exact scores
    uint32_t route_words_l1;     // [+5] the route words' L1
    uint32_t first_token;        // [+6] my row tile's first token
    uint32_t math_sync_address;  // common [0] + router_math_sync_offset: the PACK -> MATH word
};
RouterComputeArgs read_router_compute_args(
    const volatile tt_l1_ptr uint32_t* args, const RouterCommonArgs& common_args) {
    RouterComputeArgs result;
    result.arrival_order = args;
    const volatile tt_l1_ptr uint32_t* tail = args + remote_sources;
    result.done_words = tail[0];
    result.best_page_l1 = tail[1];
    result.rows_l1 = tail[2];
    result.scale_bits = tail[3];
    result.logits_l1 = tail[4];
    result.route_words_l1 = tail[5];
    result.first_token = tail[6];
    result.math_sync_address = common_args.arena_base + router_math_sync_offset;
    return result;
}
uint32_t router_tp_position = 0;  // (this chip's TP position, from the cb_ready page)

// One row block of this kernel's work: kernel_main below runs it once per block (row_block.hpp).
void process_row_block(const RouterComputeArgs& args) {
    // (the PACK -> MATH word: zero before anything - L1 scratch, PACK sets it only after the top-K)
    MATH((*reinterpret_cast<volatile uint32_t*>(args.math_sync_address) = 0));
    pack_reconfig_data_format(cb_logits);
    for (uint32_t iteration = 0; iteration < router_iterations; ++iteration) {
        // (the engine's partial logits are in my cb_logits - UNPACK; PACK on done word kPartialsIn)
        cb_wait_front(cb_ready, 1);
        if (iteration == 0) {  // (this chip's index and TP position: words 1, 2 of the ready page - every thread the
                               // same; one program for the mesh, common/chip_program.hpp)
            route_words::my_chip = read_tile_value(cb_ready, 0, 1);
            router_tp_position = read_tile_value(cb_ready, 0, 2);
        }
        // (padded_chunk, a padded forward: is my row tile of this iteration live - the BRISC's bits, in the ready page:
        // every thread the same; an all-padding tile: every CB and word as ever, no sums, scores, top-K, rows or route
        // words - its route words are zero)
        const bool live = !padded_chunk || ((read_tile_value(cb_ready, 0, 0) >> iteration) & 1);
        cb_pop_front(cb_ready, 1);
        PACK(({
            volatile uint32_t* partials_word =
                reinterpret_cast<volatile uint32_t*>(args.done_words + router_done_words::kPartialsIn);
            while (*partials_word == 0) {
            }
            *partials_word = 0;  // (re-arm)
        }));
        pack_reconfig_l1_acc(0);
        DeviceZoneScopedN("SE-RFIN");
        cb_reserve_back(cb_pack_to_unpack, 1);
        cb_push_back(cb_pack_to_unpack, 1);
        cb_wait_front(cb_pack_to_unpack, 1);  // (UNPACK: the partials are in L1)
        cb_pop_front(cb_pack_to_unpack, 1);
        cb_wait_front(cb_bias, expert_tiles);
        {
            const uint32_t bank = get_named_compile_time_arg_val(names::kBufferedLogits) ? iteration : 0;
            const uint32_t owner_block = router_partial_block(router_tp_position, tp_size, bank);
            const uint32_t score_block = router_score_block(router_tp_position, tp_size, router_iterations);
            cb_reserve_back(cb_scores, expert_tiles);
            cb_wait_front(cb_expert_index, expert_tiles);
            pack_reconfig_data_format(cb_logits);
            if constexpr (owner_down) {
                reconfig_data_format_srca(cb_logits);
            }
            uint32_t offsets[tp_size];
            for (uint32_t src = 0; src < remote_sources; ++src) {
                offsets[src] = args.arrival_order[src] * expert_tiles;
            }
            // (all in DEST at fp32: the partials, the bias unpacked straight to DEST, the adds on the SFPU - the FPU's
            // srcA / srcB hold TF32, a 10-bit mantissa: the sums and the bias add through them moved scores by up to
            // ~1e-3 and the picks of close experts with them) (a score tile a pass: DEST 0 its score, 1 its key, 2 / 3
            // the operands - the score is kept: packed in score_block in cb_logits, where the joint rows read
            // the picks' weights exactly; the key's low bits are the id)
            for (uint32_t tile = 0; tile < expert_tiles; ++tile) {
                // Padded rows consume every notification even when they skip the math.
                constexpr uint32_t prefix_parts = moe_head_owner::logits_prefix_parts(owner_down);
                for (uint32_t part = 1; logits_prefix_tiles && part <= prefix_parts; ++part) {
                    if (live && tile != part * (logits_prefix_tiles / prefix_parts)) {
                        continue;
                    }
                    cb_wait_front(cb_ready, 1);
                    cb_pop_front(cb_ready, 1);
                }
                if (!live) {
                    break;
                }
                tile_regs_acquire();
                if constexpr (!owner_down) {
                    reconfig_data_format_srca(cb_logits);
                }
                copy_init(cb_logits);
                copy_tile(cb_logits, owner_block * expert_tiles + tile, 0);
                if constexpr (remote_sources > 0) {
                    reconfig_data_format_srca(cb_logits, cb_arrivals);
                    add_router_partials<remote_sources>(offsets, tile);
                }
                {  // the owner: scores = sigmoid(logits) (ROUTER_SQRTSOFTPLUS: sqrt(softplus), ROUTER_SOFTMAX: exp),
                   // biased = scores + bias (bias^T: per row)
#ifdef ROUTER_SQRTSOFTPLUS
                    softplus_tile_init();  // (INP_FLOAT32: the fp32 polynomial, as stock ttnn.softplus on fp32)
                    softplus_tile(0, kSoftplusBetaBits, kSoftplusBetaReciprocalBits, kSoftplusThresholdBits);
                    sqrt_tile_init();
                    sqrt_tile(0);
#elif defined(ROUTER_SOFTMAX)
                   // (exp(logits): the top-k weights, score / their sum, are the softmax over the top-k; the
                    // selection is the logits' top-k)
                    exp_tile_init();
                    exp_tile(0);
#else
                    sigmoid_tile_init();
                    sigmoid_tile(0);
#endif
                    // The output-owner path copies only FP32 tiles. The SFPU
                    // operations above leave the logits copy setup intact.
                    if constexpr (!owner_down) {
                        reconfig_data_format_srca(remote_sources ? cb_arrivals : cb_logits, cb_bias);
                        copy_init(cb_bias);
                    }
                    copy_tile(cb_bias, tile, 2);
                    if constexpr (owner_down) {
                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            ckernel::sfpu::router_biased_key<expert_id_bits_mask>, 0, VectorMode::RC_custom, tile)));
                    } else {
                        add_binary_tile_init();
                        add_binary_tile(0, 2, 1);
                        // -> the top-K's keys: the expert ids into the low mantissa bits (router_topk_key: the id tile
                        // two on, DEST 3)
                        reconfig_data_format_srca(cb_bias, cb_expert_index);
                        copy_init(cb_expert_index);
                        copy_tile(cb_expert_index, tile, 3);
                        router_topk_key_tile<expert_id_bits_mask>(1);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(1, cb_scores, tile);
                pack_tile<true>(0, cb_logits, score_block * expert_tiles + tile);
                tile_regs_release();
            }
            cb_push_back(cb_scores, expert_tiles);
            // the owner's 32 tokens' top-K on the SFPU (ttnn.topk's bitonic network), each token a column, fp32
            // straight to DEST (no srcA rounding): the running top K of every column in DEST tile 0, each next 32
            // experts copied into tile 1 as keys (router_topk_key: the expert id in the low mantissa bits - one word a
            // datum, no id tiles riding the swaps); the 64-wide column sorted into K-runs (bitonic phases 0 .. log K -
            // 1), then merged run against run down to one sorted K-run on top (log(64 / K) merge + rebuild rounds) -
            // no full 64-wide sorts, nothing packed until the end
            DeviceZoneScopedN("SE-RTOPK");
            cb_wait_front(cb_scores, expert_tiles);
            if (iteration + 1 < router_iterations) {
                // Every arrival slot has been consumed, including for an all-padding
                // tile. Top-K now reads only the keys and the row builders use score_block.
                UNPACK(
                    (*reinterpret_cast<volatile uint32_t*>(args.done_words + router_done_words::kInputsConsumed) = 1));
            }
            // (the network's run: top_k's power of two, at least 4 - top_k 6 sorts the top 8, the rows take its first
            // top_k)
            constexpr uint32_t sort_run = top_k <= 4 ? 4 : top_k <= 8 ? 8 : top_k <= 16 ? 16 : 32;
            constexpr uint32_t log2_sort_run = sort_run == 8 ? 3 : sort_run == 16 ? 4 : sort_run == 32 ? 5 : 2;
            constexpr uint32_t merge_rounds = 6 - log2_sort_run;  // (log2(64 / sort_run) + 1)
            if (live) {
                tile_regs_acquire();
                if constexpr (expert_tiles == 1) {  // (one tile of candidates: no running top K is parked in DEST
                                                    // tile 2 - the column's other half is -inf keys, below every
                                                    // score; top_k <= 32 never reaches them)
                    fill_tile_init();
                    fill_tile_int<DataFormat::Int32>(0, 0xFF800000u);
                }
                reconfig_data_format_srca(cb_scores);
                copy_init(cb_scores);
                key_topk_init();
                for (uint32_t tile = 0; tile < expert_tiles; tile += 2) {
                    // (a last tile alone: against the running top K, a full round)
                    const bool alone = tile + 1 == expert_tiles;
                    // (a pair after the first: its run folded into the running top K)
                    const bool fold = tile > 0 && !alone;
                    if (alone) {
                        if constexpr (expert_tiles > 1) {
                            copy_dest_values<DataFormat::Int32>(2, 0);  // (the running top K, parked at tile - 2)
                        }
                        copy_tile(cb_scores, tile, 1);
                    } else {
                        copy_tile(cb_scores, tile, 0);
                        copy_tile(cb_scores, tile + 1, 1);
                    }
                    key_local_sort(0, 0, log2_sort_run - 1);
                    if constexpr (owner_down && sort_run == 16 && expert_tiles % 2 == 0) {
                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            ckernel::sfpu::router_join16, 0, VectorMode::RC_custom, fold, tile + 2 == expert_tiles)));
                        continue;
                    }
                    for (uint32_t merge = 0; merge + 1 < merge_rounds; ++merge) {
                        key_merge(0, merge, sort_run);
                        key_rebuild(0, false, merge, sort_run, log2_sort_run, false);
                    }
                    if (!fold) {  // the top K of the 64 a column on top: tile 0's run, descending
                        key_merge(0, merge_rounds - 1, sort_run);
                        key_rebuild(0, false, merge_rounds - 1, sort_run, log2_sort_run, true);
                    } else {  // the pair's top K into tile 1's run, ascending; the running top K (descending) into
                              // tile 0 -> one bitonic merge (max on top) + rebuild of K
                        key_merge</*idir*/ true>(0, merge_rounds - 1, sort_run);
                        key_rebuild(0, false, merge_rounds - 1, sort_run, log2_sort_run, false);
                        copy_dest_values<DataFormat::Int32>(2, 0);
                        key_merge(0, merge_rounds - 1, sort_run);
                        key_rebuild(0, false, merge_rounds - 1, sort_run, log2_sort_run, true);
                    }
                    if (tile + 2 < expert_tiles) {
                        // (parked in DEST tile 2: fused keys leave the id tiles unused)
                        copy_dest_values<DataFormat::Int32>(0, 2);
                    }
                }
                tile_regs_commit();
            }  // (live)
            if constexpr (router_iterations > 1 || row_block::BLOCKS > 1) {
                cb_pop_front(
                    cb_scores, expert_tiles);  // (copied into DEST: the next iteration's scores reuse the pages)
            }
            cb_reserve_back(cb_best, 1);
            if (live) {
                tile_regs_wait();
                pack_reconfig_data_format(cb_best);
                pack_tile(0, cb_best);
                tile_regs_release();
            }
            cb_push_back(cb_best, 1);
            PACK(({  // (drain the packer: the row builders read the best page and the scores with plain loads)
                TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::PACK);
                ckernel::tensix_sync();
            }));
            const uint32_t done_words = args.done_words;
            PACK(({  // (the last best pair packed: the joint rows can go - BRISC and NCRISC told)
                *reinterpret_cast<volatile uint32_t*>(done_words + router_done_words::kTopKDone) = 1;
                *reinterpret_cast<volatile uint32_t*>(done_words + router_done_words::kNcriscTopKDone) = 1;
            }));
            {  // the joint rows' last two shares (tokens 16 .. 23 the MATH thread, 24 .. 31 the PACK thread; soft
               // float): the cb_best page is in L1 once PACK has drained the packer (above) - PACK tells MATH
               // (math_sync_address)
                const uint32_t best_page_l1 = args.best_page_l1, rows_l1 = args.rows_l1;
                const uint32_t scores_l1 = args.logits_l1 + score_block * router_score_stride;
                const uint32_t scale_bits = args.scale_bits;
                PACK(({
                    *reinterpret_cast<volatile uint32_t*>(args.math_sync_address) = 1;
                    if (live) {
                        routing_rows::build<top_k, expert_tiles>(
                            best_page_l1,
                            scores_l1,
                            rows_l1,
                            scale_bits,
                            router_shares::first_column(router_shares::kPack),
                            router_shares::end_column(router_shares::kPack));
                    }
                    *reinterpret_cast<volatile uint32_t*>(done_words + router_done_words::kPackRowsDone) = 1;
                }));
                MATH(({
                    volatile uint32_t* pack_done = reinterpret_cast<volatile uint32_t*>(args.math_sync_address);
                    while (*pack_done == 0) {
                    }
                    if constexpr (router_iterations > 1 || row_block::BLOCKS > 1) {
                        *pack_done = 0;  // (re-arm: PACK sets it again only after the next iteration's top-K)
                    }
                    if (live) {
                        routing_rows::build<top_k, expert_tiles>(
                            best_page_l1,
                            scores_l1,
                            rows_l1,
                            scale_bits,
                            router_shares::first_column(router_shares::kMath),
                            router_shares::end_column(router_shares::kMath));
                    }
                    *reinterpret_cast<volatile uint32_t*>(done_words + router_done_words::kMathRowsDone) = 1;
                }));
            }
            // dispatch prep: the route words of my 32 owned tokens from the joint rows (BRISC's kRowsWritten: all
            // shares written), into L1 for the BRISC's write (kRouteWordsReady); off the routing chain (the UNPACK
            // thread is idle here)
            // (my row tile of this iteration)
            const uint32_t first_token =
                iterating ? args.first_token + iteration * tt::constants::TILE_HEIGHT * router_row_tiles_per_iteration
                          : args.first_token;
            const uint32_t route_words_l1 = args.route_words_l1, rows_l1_for_words = args.rows_l1;
            UNPACK(({
                volatile uint32_t* rows_written =
                    reinterpret_cast<volatile uint32_t*>(done_words + router_done_words::kRowsWritten);
                while (*rows_written == 0) {
                }
                *rows_written = 0;
                volatile uint32_t* route_words_out = reinterpret_cast<volatile uint32_t*>(route_words_l1);
                for (uint32_t column = 0; column < tt::constants::TILE_WIDTH && live; ++column) {
                    route_words::write(
                        route_words_out,
                        column,
                        reinterpret_cast<volatile const uint16_t*>(rows_l1_for_words + column * 4 * top_k),
                        first_token + column);
                }
                *reinterpret_cast<volatile uint32_t*>(done_words + router_done_words::kRouteWordsReady) = 1;
            }));
        }
        // (the cb_best page read by every share of the rows: the next iteration packs it again)
        if constexpr (router_iterations > 1 || row_block::BLOCKS > 1) {
            cb_wait_front(cb_best, 1);
            cb_pop_front(cb_best, 1);
        }
    }  // (router iterations)
}

// MATH and PACK have finished their rows. Use their local memory for
// six experts per token slice, spilling wider partitions to the same
// per-expert L1 cursor slots as the dataflow processors.
static void place_rows(uint32_t done_words, uint32_t worker) {
    namespace plan = routing_planner;
    auto* word = reinterpret_cast<volatile uint32_t*>(done_words + plan::helper_offset(worker));
    uint32_t job;
    while ((job = *word) < plan::no_job) {
    }
    if (job != plan::no_job) {
        asm volatile("fence" ::: "memory");
        auto* block = reinterpret_cast<plan::Step6Block*>(job);
        constexpr uint32_t local_size = 6 * 32;
        alignas(4) uint16_t local[local_size];
        uint32_t injections[plan::link_port_words] = {};
        plan::step6_range<local_size>(
            block->args,
            block->region_base,
            block->first_expert,
            block->first_row,
            block->expert_regions,
            block->boundaries[worker],
            block->boundaries[worker + 1],
            plan::instances,
            false,
            injections,
            local);
        for (uint32_t i = 0; i < plan::link_port_words; ++i) {
            block->helper_injections[worker][i] = injections[i];
        }
        asm volatile("fence" ::: "memory");
    }
    *word = 0;
}

void kernel_main() {
    moe_block_args::load();  // (this core's args: the page the reader hands over)
    const RouterComputeArgs args = read_router_compute_args(
        moe_block_args::arg_pointer(0), read_router_common_args(moe_block_args::common_pointer(0)));
    // (once, bf16 sources as the logits matmul had: every reconfiguration after this is an explicit *_init /
    // reconfig_data_format call)
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_pack_to_unpack, cb_pack_to_unpack, cb_logits);
    for (uint32_t block = 0; block < row_block::BLOCKS; ++block) {
        row_block::begin(block);
        process_row_block(args);
        if constexpr (routing_planner::compute_helpers) {
            MATH((place_rows(args.done_words, 0)));
            PACK((place_rows(args.done_words, 1)));
        }
        row_block::end(block);
    }
}
