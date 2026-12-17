// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <api/compute/cb_api.h>
#include <api/compute/pack.h>
#include <api/compute/reconfig_data_format.h>
#include <api/compute/reg_api.h>
#include <hostdevcommon/kernel_structs.h>
#include <tensix.h>

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/compute/transpose_dest.h"
#include "tt-train/sources/ttml/metal/common/compute_utils.hpp"
#include "tt-train/sources/ttml/metal/common/sdpa_compute_utils_common.hpp"
#include "tt-train/sources/ttml/metal/ops/relay_sdpa_bw/device/relay_schedule.hpp"

#ifndef ARCH_BLACKHOLE
#error "relay_sdpa_bw_compute is Blackhole only"
#endif

#ifdef TRISC_PACK
#include "ckernel_sfpu_binary.h"
#endif

// Everything is computed transposed, score tile (b, a) = (key tile, query tile) at index b * Bt + a:
//   S^T = K Q^T, P'^T = a P^T, dS'^T = P'^T (dP^T - D^T) = a dS^T,
//   dV_j += P'^T dO_i (short by a, scaled by sqrt(d) at the handover), dK_j += dS'^T Q_i, dQ_i^T += K_j^T dS'^T.
// score_seed arrives precomputed as -(L + 0.5 * ln(d)) * sqrt(d), so exp(a * (K Q^T + score_seed)) = a * P.

namespace {

namespace cb = ttml::metal::ops::relay_sdpa_bw::cb;
using ttml::metal::ops::relay_sdpa_bw::kHeadCarryIn;
using ttml::metal::ops::relay_sdpa_bw::kHeadCarryOut;
using ttml::metal::ops::relay_sdpa_bw::kHeadSeeded;
using ttml::metal::ops::relay_sdpa_bw::kNoCore;
using ttml::metal::ops::relay_sdpa_bw::LinearPipelineSchedule;
using ttml::metal::ops::relay_sdpa_bw::RelayHeadPlan;
using ttml::metal::ops::relay_sdpa_bw::RelayPass;
using ttml::metal::ops::relay_sdpa_bw::RelayPassKind;
using ttml::metal::ops::relay_sdpa_bw::RelaySchedule;
using ttml::metal::ops::relay_sdpa_bw::RelayScheduleMode;

constexpr uint32_t kCores = get_compile_time_arg_val(0);
constexpr uint32_t Wt = get_compile_time_arg_val(1);
constexpr uint32_t Bt = get_compile_time_arg_val(2);
constexpr uint32_t block_size = get_compile_time_arg_val(3);
constexpr uint32_t scaler_bits = get_compile_time_arg_val(4);
constexpr uint32_t inv_scaler_bits = get_compile_time_arg_val(5);
constexpr auto kMode = static_cast<RelayScheduleMode>(get_compile_time_arg_val(6));
constexpr uint32_t kSeqTiles = get_compile_time_arg_val(7);
constexpr bool kDualColumn = get_compile_time_arg_val(8) != 0U;
constexpr uint32_t kTotalBlocks = (kSeqTiles + Bt - 1U) / Bt;
constexpr RelayHeadPlan kHeadPlan(kCores, kTotalBlocks, kMode);
constexpr bool kMultiPass = kHeadPlan.multi_pass();

static_assert(Bt >= 1U, "Bt must be at least 1");

constexpr bool kRowMop = true;

constexpr uint32_t kRowTiles = Bt * Wt;
constexpr uint32_t kScoreTiles = Bt * Bt;

// One score group is a query tile against kGroup key tiles: P'^T in DST 0..kGroup-1, dS'^T in kGroup..2kGroup-1,
// at most four fp32 registers, i.e. half of DST in half-sync mode.
constexpr uint32_t kGroup = Bt > 2U ? 2U : Bt;
constexpr uint32_t kGroups = (Bt + kGroup - 1U) / kGroup;
constexpr uint32_t score_reg(const uint32_t i) {
    return i;
}
constexpr uint32_t grad_reg(const uint32_t i) {
    return kGroup + i;
}

constexpr uint32_t cb_query = cb::kQuery;
constexpr uint32_t cb_key = cb::kKey;
constexpr uint32_t cb_value = cb::kValue;
constexpr uint32_t cb_grad_output = cb::kGradOutput;
constexpr uint32_t cb_attn_mask = cb::kAttnMask;
constexpr uint32_t cb_slot_release = cb::kSlotRelease;
// Also the zero operand of the mask add, read without a wait: the writer zeroes it before it pushes c_6.
constexpr uint32_t cb_fence = cb::kFence;
constexpr uint32_t cb_neg_lse_lo = cb::kNegLseLo;
constexpr uint32_t cb_attention_weights = cb::kAttnWeights;
constexpr uint32_t cb_grad_scores = cb::kGradScores;
constexpr uint32_t cb_neg_lse_hi = cb::kNegLseHi;
constexpr uint32_t cb_neg_d_hi = cb::kNegDHi;
// Seed and out views of one buffer: the packer accumulates onto the seed where it lies.
constexpr uint32_t cb_grad_query_seed = cb::kGradQuerySeed;
constexpr uint32_t cb_key_t = cb::kKeyT;
constexpr uint32_t cb_grad_query_out = cb::kGradQueryOut;
constexpr uint32_t cb_grad_key_seed = cb::kGradKeySeed;
constexpr uint32_t cb_grad_key_accum = cb::kGradKeyAccum;
constexpr uint32_t cb_grad_key_out = cb::kGradKeyOut;
constexpr uint32_t cb_grad_value_seed = cb::kGradValueSeed;
constexpr uint32_t cb_grad_value_accum = cb::kGradValueAccum;
constexpr uint32_t cb_grad_value_out = cb::kGradValueOut;
constexpr uint32_t cb_neg_d_lo = cb::kNegDLo;

constexpr uint32_t cb_key_slot[2] = {cb::kKey, cb::kKeySlot1};
constexpr uint32_t cb_value_slot[2] = {cb::kValue, cb::kValueSlot1};
constexpr uint32_t cb_key_t_slot[2] = {cb::kKeyT, cb::kKeyTSlot1};
constexpr uint32_t cb_grad_key_accum_slot[2] = {cb::kGradKeyAccum, cb::kGradKeyAccum1};
constexpr uint32_t cb_grad_value_accum_slot[2] = {cb::kGradValueAccum, cb::kGradValueAccum1};

// Orders everything packed so far before the next unpack: packed sums must be in L1 before they are read back,
// and a DST transpose must not overlap the next matmul's SrcB unpack.
void unpacker_fence() {
    cb_reserve_back(cb_fence, onetile);
    cb_push_back(cb_fence, onetile);
    cb_wait_front(cb_fence, onetile);
    cb_pop_front(cb_fence, onetile);
}

// Each dQ tile transposed within itself, in place, exactly (unpack to DST, transpose, pack).
void transpose_packet_in_place() {
    reconfig_data_format_srca(cb_grad_scores, cb_grad_query_seed);
    for (uint32_t p = 0; p < kRowTiles; ++p) {
        tile_regs_acquire();
        // Both inits every tile: the transpose reprograms the math MOP the copy needs.
        copy_init(cb_grad_query_seed);
        copy_tile(cb_grad_query_seed, p, 0);
        transpose_dest_init</*is_32bit=*/true>(cb_grad_query_seed);
        transpose_dest</*is_32bit=*/true>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile</*out_of_order_output=*/true>(0, cb_grad_query_out, p);
        tile_regs_release();
    }
    unpacker_fence();
}

// K_j^T packed in (e, b) order, tile e * Bt + b.
void transpose_key_block(const uint32_t cb_k = cb_key, const uint32_t cb_kt = cb_key_t) {
    cb_wait_front(cb_k, kRowTiles);
    cb_reserve_back(cb_kt, kRowTiles);
    pack_reconfig_data_format(cb_kt);
    reconfig_data_format_srca(cb_k);
    transpose_init(cb_k);
    for (uint32_t e = 0; e < Wt; ++e) {
        for (uint32_t b = 0; b < Bt; ++b) {
            tile_regs_acquire();
            transpose_tile(cb_k, b * Wt + e, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_kt);
            tile_regs_release();
        }
    }
    cb_push_back(cb_kt, kRowTiles);
    cb_wait_front(cb_kt, kRowTiles);
}

void hand_over(const uint32_t cb_accum, const uint32_t cb_out, const bool scaled, const bool seeded) {
    cb_wait_front(cb_accum, kRowTiles);
    cb_reserve_back(cb_out, kRowTiles);
    pack_reconfig_data_format(cb_out);
    reconfig_data_format(cb_accum, cb_accum);
    if (seeded) {
        pack_reconfig_l1_acc(1);
    }
    copy_init(cb_accum);
    if (scaled) {
        binop_with_scalar_tile_init();
    }
    for (uint32_t p = 0; p < kRowTiles; ++p) {
        tile_regs_acquire();
        copy_tile(cb_accum, p, 0);
        if (scaled) {
            mul_unary_tile(0, inv_scaler_bits);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    if (seeded) {
        pack_reconfig_l1_acc(0);
    }
    cb_push_back(cb_out, kRowTiles);
    cb_pop_front(cb_accum, kRowTiles);
}

// When seeded, the writer's DRAM seed already lies in the out slot, and the packer adds the accumulator onto it.
void handover_column_gradients(const bool seeded) {
    if (seeded) {
        cb_wait_front(cb_grad_value_seed, kRowTiles);
        cb_wait_front(cb_grad_key_seed, kRowTiles);
    }
    hand_over(cb_grad_value_accum, cb_grad_value_out, /*scaled=*/true, seeded);
    hand_over(cb_grad_key_accum, cb_grad_key_out, /*scaled=*/false, seeded);
    if (seeded) {
        cb_pop_front(cb_grad_value_seed, kRowTiles);
        cb_pop_front(cb_grad_key_seed, kRowTiles);
    }
}

// P'^T and dS'^T are read back through 19-bit Src registers: round them to that width in the packer rather than
// let the unpacker truncate, which biases every product by -2^-11 on average. The next pack reconfig clears it.
void pack_score_outputs_rounded() {
    pack_reconfig_data_format(cb_attention_weights);
    PACK((cfg_reg_rmw_tensix<PCK_DEST_RD_CTRL_Round_10b_mant_RMW>(1)));
}

// Adds row 0 of a bf16 tile (broadcast across all rows) into FP32 DEST in 8 cycles via B2D ROW ELWADD.
void bcast_row_acc_init(const uint32_t cb) {
    UNPACK((llk_unpack_A_init<BroadcastType::ROW, /*acc_to_dest=*/true>(false, false, cb)));
    MATH((llk_math_eltwise_unary_datacopy_init<
          DataCopyType::B2D,
          /*is_fp32_dest_acc_en=*/true,
          BroadcastType::ROW,
          /*is_int_fpu_en=*/false,
          PackMode::Default,
          /*acc_to_dest=*/true>(cb)));
}

void bcast_row_acc(const uint32_t cb, const uint32_t tile_idx, const uint32_t dst_idx) {
    UNPACK((llk_unpack_A<BroadcastType::ROW, /*acc_to_dest=*/true>(cb, tile_idx)));
    MATH((llk_math_eltwise_unary_datacopy<
          DataCopyType::B2D,
          /*is_fp32_dest_acc_en=*/true,
          BroadcastType::ROW,
          /*unpack_to_dest=*/false,
          /*acc_to_dest=*/true>(dst_idx, cb)));
}

// Both hi and lo halves are bf16 (same format as K/V/Q/dO), so compute_scores never reconfigures SrcB.
// DEST is already zeroed by tile_regs_release(), so both halves accumulate directly via 8-cycle B2D ROW ELWADD.
void broadcast_group_statistics(const uint32_t a, const uint32_t n_live) {
    bcast_row_acc_init(cb_neg_lse_hi);
    for (uint32_t i = 0; i < n_live; ++i) {
        bcast_row_acc(cb_neg_lse_hi, a, score_reg(i));
        bcast_row_acc(cb_neg_lse_lo, a, score_reg(i));
        bcast_row_acc(cb_neg_d_hi, a, grad_reg(i));
        bcast_row_acc(cb_neg_d_lo, a, grad_reg(i));
    }
}

void score_group_matmuls(
    const uint32_t cb_k,
    const uint32_t cb_v,
    const uint32_t a,
    const uint32_t b0,
    const uint32_t n_live,
    const bool masks_tile) {
    matmul_block_init<kRowMop>(cb_k, cb_query, /*transpose=*/1U, /*ct_dim=*/1U, /*rt_dim=*/n_live, /*kt_dim=*/Wt);
    matmul_block_k<kRowMop>(
        cb_k,
        cb_query,
        b0 * Wt,
        a * Wt,
        score_reg(0),
        /*transpose=*/1U,
        /*ct_dim=*/1U,
        /*rt_dim=*/n_live,
        Wt,
        Wt,
        /*in1_k_stride=*/1U);
    matmul_block_k<kRowMop>(
        cb_v,
        cb_grad_output,
        b0 * Wt,
        a * Wt,
        grad_reg(0),
        /*transpose=*/1U,
        /*ct_dim=*/1U,
        /*rt_dim=*/n_live,
        Wt,
        Wt,
        /*in1_k_stride=*/1U);
    if (masks_tile) {
        add_init(cb_attn_mask, cb_fence, /*acc_to_dest=*/true);
        add_tiles(cb_attn_mask, cb_fence, 0, 0, score_reg(a - b0));
    }
}

#ifdef TRISC_PACK
// The softmax gradient runs on the pack thread's SFPU while the math thread starts the next group's matmuls. These are
// the math-thread SFPU calls without their wait for an idle FPU, which would hold them behind those matmuls.
// The SFPU registers are shared between threads: the math thread's only SFPU work, the dV handover, comes at least one
// DST section after the last score group, so this one is released by then.
namespace pack_sfpu {

template <typename Fn>
void each_face(const uint32_t dst, Fn&& fn) {
    ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst);
    for (uint32_t face = 0; face < 4U; ++face) {
        fn();
        ckernel::math::inc_dst_addr<8>();
        ckernel::math::inc_dst_addr<8>();
    }
    ckernel::math::clear_dst_reg_addr();
}

// Folds the FP32 attention scale into LREG12 = scaler * (1/ln2) and loads LREG13 = c2 on TRISC_PACK.
void init_exp() {
    ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(
        sdpa_calculate_exponential_face_init</*SCALE_EN=*/true, scaler_bits>);
}

void softmax_grad(const uint32_t n_live) {
    // tile_regs_wait holds only the packer until the math thread's commit.
    TTI_SEMWAIT(p_stall::STALL_SFPU, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
    for (uint32_t i = 0; i < n_live; ++i) {
        each_face(score_reg(i), [] {
            sdpa_calculate_exponential_face</*ITERATIONS=*/8, /*CLAMP_NEGATIVE=*/false, DST_ACCUM_MODE>();
        });
    }
    for (uint32_t i = 0; i < n_live; ++i) {
        each_face(0U, [i] {
            ckernel::sfpu::calculate_sfpu_binary_mul<APPROX, ckernel::BinaryOp::MUL, 8, DST_ACCUM_MODE>(
                grad_reg(i), score_reg(i), grad_reg(i));
        });
    }
    TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
}

}  // namespace pack_sfpu
#endif

void score_group(
    const uint32_t cb_k,
    const uint32_t cb_v,
    const uint32_t a,
    const uint32_t b0,
    const uint32_t n_live,
    const bool masks_tile) {
    tile_regs_acquire();
    broadcast_group_statistics(a, n_live);
    score_group_matmuls(cb_k, cb_v, a, b0, n_live, masks_tile);
    tile_regs_commit();
    tile_regs_wait();
    PACK((pack_sfpu::softmax_grad(n_live)));
    for (uint32_t i = 0; i < n_live; ++i) {
        const uint32_t tile = (b0 + i) * Bt + a;
        pack_tile</*out_of_order_output=*/true>(score_reg(i), cb_attention_weights, tile);
        pack_tile</*out_of_order_output=*/true>(grad_reg(i), cb_grad_scores, tile);
    }
    tile_regs_release();
}

// On a diagonal pair the score tiles with b > a are wholly masked: never computed, packed or read. An odd Bt leaves
// a last group of one key tile.
uint32_t live_tiles(const uint32_t a, const uint32_t b0, const bool skip_masked) {
    const uint32_t end = skip_masked ? a + 1U : Bt;
    if (b0 >= end) {
        return 0U;
    }
    return end - b0 < kGroup ? end - b0 : kGroup;
}

void compute_scores(
    const bool diagonal, const bool skip_masked, const uint32_t cb_k = cb_key, const uint32_t cb_v = cb_value) {
    cb_reserve_back(cb_attention_weights, kScoreTiles);
    cb_reserve_back(cb_grad_scores, kScoreTiles);
    pack_score_outputs_rounded();
    reconfig_data_format(cb_query, cb_k);
    for (uint32_t a = 0; a < Bt; ++a) {
        for (uint32_t h = 0; h < kGroups; ++h) {
            const uint32_t b0 = h * kGroup;
            const uint32_t n_live = live_tiles(a, b0, skip_masked);
            if (n_live == 0U) {
                continue;
            }
            score_group(cb_k, cb_v, a, b0, n_live, diagonal && b0 + n_live > a);
        }
    }
    cb_push_back(cb_attention_weights, kScoreTiles);
    cb_push_back(cb_grad_scores, kScoreTiles);
    cb_wait_front(cb_attention_weights, kScoreTiles);
    cb_wait_front(cb_grad_scores, kScoreTiles);
}

// The packet carries dQ^T tile-transposed. A row's first visit overwrites the slot (dQ starts at zero), and only its
// final spill is transposed back to DRAM's layout; inter-streak spills stay tile-transposed.
void update_grad_query(
    const bool row_seeded, const bool row_continues, const bool skip_masked, const uint32_t cb_kt = cb_key_t) {
    cb_wait_front(cb_grad_query_seed, kRowTiles);
    cb_reserve_back(cb_grad_query_out, kRowTiles);
    pack_reconfig_data_format(cb_grad_query_out);
    reconfig_data_format(cb_grad_scores, cb_kt);
    matmul_block_init<kRowMop>(
        cb_kt, cb_grad_scores, /*transpose=*/0, /*ct_dim=*/1U, /*rt_dim=*/block_size, /*kt_dim=*/Bt);
    pack_reconfig_l1_acc(row_seeded ? 1 : 0);
    for (uint32_t a = 0; a < Bt; ++a) {
        const uint32_t k_steps = skip_masked ? a + 1U : Bt;
        for (uint32_t k0 = 0; k0 < Wt; k0 += block_size) {
            tile_regs_acquire();
            matmul_block_k<kRowMop>(
                cb_kt, cb_grad_scores, k0 * Bt, a, /*idst=*/0U, /*transpose=*/0, 1U, block_size, Bt, k_steps, Bt);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t bi = 0; bi < block_size; ++bi) {
                pack_tile</*out_of_order_output=*/true>(bi, cb_grad_query_out, a * Wt + k0 + bi);
            }
            tile_regs_release();
        }
    }
    pack_reconfig_l1_acc(0);
    if (!row_continues) {
        unpacker_fence();
        transpose_packet_in_place();
    }
    cb_push_back(cb_grad_query_out, kRowTiles);
    cb_pop_front(cb_grad_query_seed, kRowTiles);
}

// cb_accum holds exactly kRowTiles pages, so after a push the packer's sequential write position is the slot's start
// again, and pop + reserve rewinds the counters without moving it.
void accumulate_column_gradient(
    const uint32_t cb_scores,
    const uint32_t cb_rows,
    const uint32_t cb_accum,
    const bool accumulate,
    const bool skip_masked) {
    if (accumulate) {
        pack_reconfig_l1_acc(1);
    } else {
        cb_reserve_back(cb_accum, kRowTiles);
    }
    for (uint32_t b = 0; b < Bt; ++b) {
        const uint32_t a0 = skip_masked ? b : 0U;
        const uint32_t k_steps = Bt - a0;
        for (uint32_t k0 = 0; k0 < Wt; k0 += block_size) {
            tile_regs_acquire();
            matmul_block_k<kRowMop>(
                cb_scores,
                cb_rows,
                b * Bt + a0,
                a0 * Wt + k0,
                /*idst=*/0U,
                /*transpose=*/0,
                block_size,
                1U,
                Bt,
                k_steps,
                Wt);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t bi = 0; bi < block_size; ++bi) {
                pack_tile(bi, cb_accum);
            }
            tile_regs_release();
        }
    }
    if (accumulate) {
        pack_reconfig_l1_acc(0);
        cb_pop_front(cb_accum, kRowTiles);
        cb_reserve_back(cb_accum, kRowTiles);
    }
    cb_push_back(cb_accum, kRowTiles);
    cb_wait_front(cb_accum, kRowTiles);
}

// The conditional reconfigs name what the previous step left: dQ's pack target and dO in SrcA (dV's second operand).
void update_column_gradients(const bool accumulate, const bool skip_masked) {
    pack_reconfig_data_format(cb_grad_query_out, cb_grad_value_accum);
    reconfig_data_format(cb_grad_output, cb_attention_weights);
    matmul_block_init<kRowMop>(
        cb_attention_weights, cb_grad_output, /*transpose=*/0, /*ct_dim=*/block_size, /*rt_dim=*/1U, /*kt_dim=*/Bt);
    accumulate_column_gradient(cb_attention_weights, cb_grad_output, cb_grad_value_accum, accumulate, skip_masked);

    pack_reconfig_data_format(cb_grad_value_accum, cb_grad_key_accum);
    reconfig_data_format_srca(cb_grad_output, cb_query);
    matmul_block_init<kRowMop>(
        cb_grad_scores, cb_query, /*transpose=*/0, /*ct_dim=*/block_size, /*rt_dim=*/1U, /*kt_dim=*/Bt);
    accumulate_column_gradient(cb_grad_scores, cb_query, cb_grad_key_accum, accumulate, skip_masked);
}

// A column change releases K_j, V_j and K_j^T; the writer's reserve for the next column waits on these pops.
void begin_column(const bool releases_previous) {
    if (releases_previous) {
        cb_pop_front(cb_key, kRowTiles);
        cb_pop_front(cb_value, kRowTiles);
        cb_pop_front(cb_key_t, kRowTiles);
    }
    transpose_key_block();
}

void wait_packet(const uint32_t cb_v = cb_value) {
    cb_wait_front(cb_query, kRowTiles);
    cb_wait_front(cb_v, kRowTiles);
    cb_wait_front(cb_grad_output, kRowTiles);
    cb_wait_front(cb_neg_lse_hi, Bt);
    cb_wait_front(cb_neg_d_hi, Bt);
    cb_wait_front(cb_neg_lse_lo, Bt);
    cb_wait_front(cb_neg_d_lo, Bt);
}

// The token is pushed on the pack thread after the last pack, and every unpack read of the slot precedes that pack.
// Do not add an unpack read of the slot after the last matmul.
void release_packet() {
    cb_pop_front(cb_query, kRowTiles);
    cb_pop_front(cb_grad_output, kRowTiles);
    cb_pop_front(cb_neg_lse_hi, Bt);
    cb_pop_front(cb_neg_d_hi, Bt);
    cb_pop_front(cb_neg_lse_lo, Bt);
    cb_pop_front(cb_neg_d_lo, Bt);
    cb_pop_front(cb_attention_weights, kScoreTiles);
    cb_pop_front(cb_grad_scores, kScoreTiles);
    cb_reserve_back(cb_slot_release, onetile);
    cb_push_back(cb_slot_release, onetile);
}

// Dual-column resident accumulation: reserves once on the first visit and packs in place with l1_acc on subsequent
// visits; pushed only once when the GQA unit completes so BRISC reads dK directly without a copy handover.
void accumulate_column_gradient_resident(
    const uint32_t cb_scores,
    const uint32_t cb_rows,
    const uint32_t cb_accum,
    const bool accumulate,
    const bool skip_masked) {
    if (accumulate) {
        pack_reconfig_l1_acc(1);
    } else {
        cb_reserve_back(cb_accum, kRowTiles);
    }
    for (uint32_t b = 0; b < Bt; ++b) {
        const uint32_t a0 = skip_masked ? b : 0U;
        const uint32_t k_steps = Bt - a0;
        for (uint32_t k0 = 0; k0 < Wt; k0 += block_size) {
            tile_regs_acquire();
            matmul_block_k<kRowMop>(
                cb_scores,
                cb_rows,
                b * Bt + a0,
                a0 * Wt + k0,
                /*idst=*/0U,
                /*transpose=*/0,
                block_size,
                1U,
                Bt,
                k_steps,
                Wt);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t bi = 0; bi < block_size; ++bi) {
                pack_tile</*out_of_order_output=*/true>(bi, cb_accum, b * Wt + k0 + bi);
            }
            tile_regs_release();
        }
    }
    if (accumulate) {
        pack_reconfig_l1_acc(0);
    }
}

void update_column_gradients_resident(const uint32_t slot, const bool accumulate, const bool skip_masked) {
    const uint32_t cb_dv_acc = cb_grad_value_accum_slot[slot];
    const uint32_t cb_dk_acc = cb_grad_key_accum_slot[slot];
    pack_reconfig_data_format(cb_grad_query_out, cb_dv_acc);
    reconfig_data_format(cb_grad_output, cb_attention_weights);
    matmul_block_init<kRowMop>(
        cb_attention_weights, cb_grad_output, /*transpose=*/0, /*ct_dim=*/block_size, /*rt_dim=*/1U, /*kt_dim=*/Bt);
    accumulate_column_gradient_resident(cb_attention_weights, cb_grad_output, cb_dv_acc, accumulate, skip_masked);

    pack_reconfig_data_format(cb_dv_acc, cb_dk_acc);
    reconfig_data_format_srca(cb_grad_output, cb_query);
    matmul_block_init<kRowMop>(
        cb_grad_scores, cb_query, /*transpose=*/0, /*ct_dim=*/block_size, /*rt_dim=*/1U, /*kt_dim=*/Bt);
    accumulate_column_gradient_resident(cb_grad_scores, cb_query, cb_dk_acc, accumulate, skip_masked);
}

void handover_dual_column_gradients() {
    for (uint32_t k = 0U; k < 2U; ++k) {
        cb_pop_front(cb_key_slot[k], kRowTiles);
        cb_pop_front(cb_value_slot[k], kRowTiles);
        cb_pop_front(cb_key_t_slot[k], kRowTiles);
    }
    cb_push_back(cb_grad_key_accum_slot[0], kRowTiles);
    cb_push_back(cb_grad_key_accum_slot[1], kRowTiles);
    cb_push_back(cb_grad_value_accum_slot[0], kRowTiles);
    cb_push_back(cb_grad_value_accum_slot[1], kRowTiles);
    hand_over(cb_grad_value_accum_slot[0], cb_grad_value_out, /*scaled=*/true, /*seeded=*/false);
    hand_over(cb_grad_value_accum_slot[1], cb_grad_value_out, /*scaled=*/true, /*seeded=*/false);
}

void run_dual_column_compute(const uint32_t core, const uint32_t heads) {
    constexpr RelaySchedule sched(kCores, RelayScheduleMode::Causal);
    const uint32_t j0 = sched.pair(core, 0U).j;
    bool slot_loaded[2] = {false, false};
    bool slot_seen[2] = {false, false};
    for (uint32_t n = 0U; n < heads; ++n) {
        const uint32_t flags = get_arg_val<uint32_t>(2U + n);
        const bool carry_in = (flags & kHeadCarryIn) != 0U;
        const bool carry_out = (flags & kHeadCarryOut) != 0U;
        if (!carry_in) {
            slot_loaded[0] = false;
            slot_loaded[1] = false;
            slot_seen[0] = false;
            slot_seen[1] = false;
        }
        for (uint32_t t = 0U; t <= sched.last_step(); ++t) {
            const auto pair = sched.pair(core, t);
            const uint32_t slot = pair.j == j0 ? 0U : 1U;
            const bool diagonal = sched.is_masked_diagonal(pair);
            const bool skip_masked = Bt > 1U && diagonal;
            if (!slot_loaded[slot]) {
                transpose_key_block(cb_key_slot[slot], cb_key_t_slot[slot]);
                slot_loaded[slot] = true;
            }
            wait_packet(cb_value_slot[slot]);
            compute_scores(diagonal, skip_masked, cb_key_slot[slot], cb_value_slot[slot]);
            const bool row_seeded = sched.prev_consumer(pair.i, t) != kNoCore || sched.is_later_streak_start(pair.i, t);
            const bool row_continues = sched.next_consumer(pair.i, t) != kNoCore || sched.has_later_active(pair.i, t);
            update_grad_query(row_seeded, row_continues, skip_masked, cb_key_t_slot[slot]);
            update_column_gradients_resident(slot, /*accumulate=*/slot_seen[slot], skip_masked);
            slot_seen[slot] = true;
            release_packet();
            if (t == sched.last_step() && !carry_out) {
                handover_dual_column_gradients();
            }
        }
    }
}

void align_slot_parity() {
    cb_wait_front(cb_query, kRowTiles);
    cb_pop_front(cb_query, kRowTiles);
    cb_wait_front(cb_grad_output, kRowTiles);
    cb_pop_front(cb_grad_output, kRowTiles);
    cb_wait_front(cb_grad_query_seed, kRowTiles);
    cb_pop_front(cb_grad_query_seed, kRowTiles);
    cb_reserve_back(cb_grad_query_out, kRowTiles);
    cb_push_back(cb_grad_query_out, kRowTiles);
}

void run_causal_diag_compute(
    uint32_t pos,
    const RelayPass& pass,
    bool head_seeded,
    bool& has_column,
    bool& column_seeded,
    uint32_t& local_slots) {
    const RelaySchedule sched(pass.active_cores, RelayScheduleMode::Causal);
    const uint32_t c = sched.snake_core_at(pos);
    for (uint32_t t = 0U; t < pass.steps; ++t) {
        const auto pair = sched.pair(c, t);
        const bool diagonal = sched.is_masked_diagonal(pair);
        const bool skip_masked = Bt > 1U && diagonal;
        const bool column_starts = (t == 0U && !pass.k_carry_in) || sched.changes_column(c, t);
        if (column_starts) {
            begin_column(has_column);
            has_column = true;
            column_seeded = head_seeded || sched.revisits_column(c, t);
        }
        wait_packet();
        compute_scores(diagonal, skip_masked);
        const bool row_seeded =
            pass.row_seeded || sched.prev_consumer(pair.i, t) != kNoCore || sched.is_later_streak_start(pair.i, t);
        const bool row_continues =
            pass.row_continues || sched.next_consumer(pair.i, t) != kNoCore || sched.has_later_active(pair.i, t);
        update_grad_query(row_seeded, row_continues, skip_masked);
        update_column_gradients(/*accumulate=*/!column_starts, skip_masked);
        release_packet();
        if ((t + 1U == pass.steps && !pass.k_carry_out) ||
            (t + 1U < pass.steps && sched.changes_column(c, t + 1U))) {
            handover_column_gradients(column_seeded);
        }
        ++local_slots;
    }
}

void run_linear_compute(
    uint32_t pos,
    const RelayPass& pass,
    bool head_seeded,
    bool& has_column,
    bool& column_seeded,
    uint32_t& local_slots) {
    const uint32_t sub_idx = pos / pass.sub_cores;
    const uint32_t lin_p = (pos % pass.sub_cores) + 1U;
    const uint32_t n_rows = RelayHeadPlan::sub_strip_rows(pass, sub_idx);
    const LinearPipelineSchedule lin(pass.sub_cores, n_rows);
    if (!pass.k_carry_in) {
        begin_column(has_column);
        has_column = true;
        column_seeded = head_seeded || pass.k_seeded_in_head || (sub_idx > 0U);
    }
    for (uint32_t t = 0U; t < n_rows; ++t) {
        wait_packet();
        compute_scores(/*diagonal=*/false, /*skip_masked=*/false);
        const bool row_seeded = pass.row_seeded || lin.was_active_before(lin_p, t);
        const bool row_continues =
            pass.row_continues || lin.next_consumer(lin_p, t) != kNoCore || lin.has_later_active(lin_p, t);
        update_grad_query(row_seeded, row_continues, /*skip_masked=*/false);
        update_column_gradients(/*accumulate=*/pass.k_carry_in || t > 0U, /*skip_masked=*/false);
        release_packet();
        if (t + 1U == n_rows && !pass.k_carry_out) {
            handover_column_gradients(column_seeded);
        }
        ++local_slots;
    }
}

void run_multi_pass_compute(uint32_t pos, uint32_t heads) {
    bool has_column = false;
    bool column_seeded = false;
    uint32_t s_base = 0U;
    uint32_t local_slots = 0U;
    for (uint32_t n = 0U; n < heads; ++n) {
        const bool head_seeded = (get_arg_val<uint32_t>(2U + n) & kHeadSeeded) != 0U;
        for (uint32_t p_idx = 0U; p_idx < kHeadPlan.num_passes(); ++p_idx) {
            const RelayPass pass = kHeadPlan.pass(p_idx);
            if (pos < pass.active_cores) {
                if (pass.kind == RelayPassKind::CausalDiag) {
                    run_causal_diag_compute(pos, pass, head_seeded, has_column, column_seeded, local_slots);
                } else if (pass.kind == RelayPassKind::LinearFull) {
                    run_linear_compute(pos, pass, head_seeded, has_column, column_seeded, local_slots);
                } else {
                    begin_column(has_column);
                    has_column = true;
                    wait_packet();
                    compute_scores(/*diagonal=*/true, /*skip_masked=*/Bt > 1U);
                    update_grad_query(pass.row_seeded, pass.row_continues, /*skip_masked=*/Bt > 1U);
                    update_column_gradients(/*accumulate=*/false, /*skip_masked=*/Bt > 1U);
                    release_packet();
                    handover_column_gradients(head_seeded);
                    ++local_slots;
                }
            }
            s_base += pass.steps;
            if ((local_slots & 1U) != (s_base & 1U)) {
                align_slot_parity();
                ++local_slots;
            }
        }
    }
}

}  // namespace

void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t heads = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_key, cb_key_t);
    PACK((pack_sfpu::init_exp()));
    cb_wait_front(cb_attn_mask, onetile);

    if constexpr (kMultiPass) {
        run_multi_pass_compute(core, heads);
        return;
    }

    if constexpr (kDualColumn) {
        run_dual_column_compute(core, heads);
        return;
    }

    constexpr RelaySchedule sched(kCores, kMode);
    bool column_seeded = false;
    for (uint32_t n = 0U; n < heads; ++n) {
        const uint32_t flags = get_arg_val<uint32_t>(2U + n);
        const bool seeded = (flags & kHeadSeeded) != 0U;
        const bool carry_in = (flags & kHeadCarryIn) != 0U;
        const bool carry_out = (flags & kHeadCarryOut) != 0U;
        for (uint32_t t = 0; t <= sched.last_step(); ++t) {
            const auto pair = sched.pair(core, t);
            const bool diagonal = sched.is_masked_diagonal(pair);
            const bool skip_masked = Bt > 1U && diagonal;
            const bool column_starts = (t == 0U && !carry_in) || sched.changes_column(core, t);
            if (column_starts) {
                begin_column(/*releases_previous=*/n > 0U || t > 0U);
                column_seeded = seeded || sched.revisits_column(core, t);
            }
            wait_packet();
            compute_scores(diagonal, skip_masked);
            const bool row_seeded = sched.prev_consumer(pair.i, t) != kNoCore || sched.is_later_streak_start(pair.i, t);
            const bool row_continues = sched.next_consumer(pair.i, t) != kNoCore || sched.has_later_active(pair.i, t);
            update_grad_query(row_seeded, row_continues, skip_masked);
            update_column_gradients(/*accumulate=*/!column_starts, skip_masked);
            if ((t == sched.last_step() && !carry_out) ||
                (t < sched.last_step() && sched.changes_column(core, t + 1U))) {
                handover_column_gradients(column_seeded);
            }
            release_packet();
        }
    }
}
