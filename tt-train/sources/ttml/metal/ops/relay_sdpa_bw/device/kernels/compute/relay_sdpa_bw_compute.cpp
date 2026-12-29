// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tensix.h>

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "tt-train/sources/ttml/metal/common/sdpa_compute_utils_common.hpp"
#include "tt-train/sources/ttml/metal/ops/relay_sdpa_bw/device/relay_schedule.hpp"

#ifndef ARCH_BLACKHOLE
#error "relay_sdpa_bw_compute is Blackhole only"
#endif

#ifdef TRISC_PACK
#include "ckernel_sfpu_binary.h"
#endif

// FlashAttention-2 backward pass executed in transposed layout over (row i, col j) block pairs of Bt x Wt tiles.
// Score tiles are indexed by (b, a) = (key tile, query tile) at b * Bt + a:
//   Stage 0 (on column load): K_j -> K_j^T in (e, b) order
//   Stage 1 (scores):         S^T   = K_j Q_i^T,   P'^T  = exp(a * (S^T + score_seed)) = a * P^T   (a = 1 / sqrt(d))
//                             dP^T  = V_j dO_i^T,  dS'^T = P'^T * (dP^T - D_i)         = a * dS^T
//   Stage 2 (row grad):       dQ_i^T += K_j^T dS'^T              (stays tile-transposed until row i's final visit)
//   Stage 3 (col grads):      dV_j   += P'^T dO_i                (missing factor sqrt(d), applied once at handover)
//                             dK_j   += dS'^T Q_i
//   Stage 4 (col handover):   dV_j *= sqrt(d), flush dV_j and dK_j (+ DRAM seed if revisited or head-seeded)
//
// Host precomputes score_seed = -(L + 0.5 * ln(d)) * sqrt(d) so folding a = 1 / sqrt(d) into the SFPU exp constant
// yields P'^T = a * P^T directly: dQ and dK need no extra scaling, and dV rescales once per column run.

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
static_assert(!kDualColumn || (!kMultiPass && kMode == RelayScheduleMode::Causal));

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
    cb_reserve_back(cb_fence, 1U);
    cb_push_back(cb_fence, 1U);
    cb_wait_front(cb_fence, 1U);
    cb_pop_front(cb_fence, 1U);
}

// Finalize dQ_i on its last active step: transpose each tile in place from dQ_i^T back to standard DRAM tile layout
// (UNP0 face swap + 32-bit DST transpose, pack). Runs once per row block, never on intermediate relay hops or spills.
void transpose_packet_in_place() {
    reconfig_data_format_srca(cb_grad_query_seed);
    transpose_init(cb_grad_query_seed);
    for (uint32_t p = 0; p < kRowTiles; ++p) {
        tile_regs_acquire();
        transpose_tile(cb_grad_query_seed, p, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile</*out_of_order_output=*/true>(0, cb_grad_query_out, p);
        tile_regs_release();
    }
    unpacker_fence();
}

// Stage 0: transpose the column-stationary K_j into K_j^T in (e, b) tile order (tile e * Bt + b).
// Tensix matmul transpose=1 only transposes in1 (SrcB), so K_j needs both orientations: un-transposed for K_j Q_i^T
// in Stage 1, and pre-transposed here once per column load for K_j^T dS'^T in Stage 2.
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

// Copy a finished column accumulator (dV_j or dK_j) from cb_accum into the writer's cb_out.
// For dV_j (scaled=true), multiplies by sqrt(d) (inv_scaler_bits) to undo the 1/sqrt(d) folded into P'^T.
// When seeded=true (column revisit or later head in a GQA copy), cb_out holds the DRAM partial and packer L1_acc adds onto it.
void hand_over(
    const uint32_t cb_accum, const uint32_t cb_out, const uint32_t cb_prev_pack, const bool scaled, const bool seeded) {
    cb_wait_front(cb_accum, kRowTiles);
    cb_reserve_back(cb_out, kRowTiles);
    pack_reconfig_data_format(cb_prev_pack, cb_out);
    reconfig_data_format_srca(cb_accum);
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

// Stage 4: hand off finished column gradients (dV_j, dK_j) to the writer for DRAM flush on column swap / head end.
// When seeded, the writer's DRAM seed already lies in the out slot, and the packer adds the accumulator onto it.
void handover_column_gradients(const bool seeded) {
    if (seeded) {
        cb_wait_front(cb_grad_value_seed, kRowTiles);
        cb_wait_front(cb_grad_key_seed, kRowTiles);
    }
    hand_over(cb_grad_value_accum, cb_grad_value_out, cb_grad_key_accum, /*scaled=*/true, seeded);
    hand_over(cb_grad_key_accum, cb_grad_key_out, cb_grad_value_out, /*scaled=*/false, seeded);
    if (seeded) {
        cb_pop_front(cb_grad_value_seed, kRowTiles);
        cb_pop_front(cb_grad_key_seed, kRowTiles);
    }
}

// P'^T and dS'^T are read back through 19-bit Src registers: round them to that width in the packer rather than
// let the unpacker truncate, which biases every product by -2^-11 on average. Cleared explicitly after score packing.
void set_pack_round_10b_mant(const bool enable) {
    PACK(TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK));
    PACK(cfg_reg_rmw_tensix<PCK_DEST_RD_CTRL_Round_10b_mant_RMW>(enable ? 1U : 0U));
}

// Adds row 0 of a bf16 tile (broadcast across all rows) into FP32 DEST via 8-ELWADD B2D ROW broadcast.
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

// Stage 1a: pre-seed FP32 DST before the score matmuls so score_seed and -D are folded in with zero extra add passes:
//   score_reg(i) = score_seed[a] = -(L_i + 0.5 * ln(d)) * sqrt(d)
//   grad_reg(i)  = -D_i = -rowsum(dO_i * O_i)
// Both hi and lo halves are bf16 (same format as K/V/Q/dO), so compute_scores never reconfigures SrcB.
// DEST is already zeroed by tile_regs_release(), so both halves accumulate directly via B2D ROW ELWADD.
void broadcast_group_statistics(const uint32_t a, const uint32_t n_live) {
    bcast_row_acc_init(cb_neg_lse_hi);
    for (uint32_t i = 0; i < n_live; ++i) {
        bcast_row_acc(cb_neg_lse_hi, a, score_reg(i));
        bcast_row_acc(cb_neg_lse_lo, a, score_reg(i));
        bcast_row_acc(cb_neg_d_hi, a, grad_reg(i));
        bcast_row_acc(cb_neg_d_lo, a, grad_reg(i));
    }
}

// Stage 1b: accumulate the two score matmuls onto the pre-seeded DST registers for query tile a and key tiles b0..:
//   score_reg(0..n_live-1) += K_j[b0..] @ Q_i[a]^T    (= S^T + score_seed)
//   grad_reg(0..n_live-1)  += V_j[b0..] @ dO_i[a]^T   (= dP^T - D_i)
// On a causal diagonal block, adds the transposed causal mask (-inf on b > a) onto the diagonal tile b == a.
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

// Stage 1c: run one score group (query tile a vs n_live key tiles starting at b0) through one half-sync DST section:
//   MATH: pre-seed DST with (score_seed, -D_i) -> FPU matmuls (K Q^T, V dO^T) + optional diagonal mask -> commit
//   PACK: SFPU P'^T = exp(a * score_reg), dS'^T = P'^T * grad_reg -> pack both into (b, a) score CB slots -> release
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

// Stage 1: recompute transposed attention weights P'^T = a * P^T and score gradients dS'^T = a * dS^T into L1 scratch.
// Sweeps all Bt x Bt score tiles in groups of kGroup <= 2 so each group fits in one half of FP32 DST (4 tiles).
void compute_scores(
    const bool diagonal,
    const bool skip_masked,
    const bool column_starts,
    const uint32_t cb_k = cb_key,
    const uint32_t cb_v = cb_value) {
    cb_reserve_back(cb_attention_weights, kScoreTiles);
    cb_reserve_back(cb_grad_scores, kScoreTiles);
    pack_reconfig_data_format(column_starts ? cb_key_t : cb_grad_key_accum, cb_attention_weights);
    set_pack_round_10b_mant(true);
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
    set_pack_round_10b_mant(false);
    cb_push_back(cb_attention_weights, kScoreTiles);
    cb_push_back(cb_grad_scores, kScoreTiles);
    cb_wait_front(cb_attention_weights, kScoreTiles);
    cb_wait_front(cb_grad_scores, kScoreTiles);
}

// Stage 2: accumulate row gradient dQ_i^T += K_j^T @ dS'^T into the aliased packet buffer (seed/out share one slot).
// On a row's first visit (row_seeded=false), L1_acc=0 overwrites the slot; on relayed/reloaded visits (true),
// L1_acc=1 adds directly onto the running dQ_i^T in L1. Inter-streak spills and relay hops stay tile-transposed; only
// the row's final visit (!row_continues) transposes dQ_i in place back to DRAM layout before handing off to the reader.
void update_grad_query(
    const bool row_seeded, const bool row_continues, const bool skip_masked, const uint32_t cb_kt = cb_key_t) {
    cb_wait_front(cb_grad_query_seed, kRowTiles);
    cb_reserve_back(cb_grad_query_out, kRowTiles);
    pack_reconfig_data_format(cb_grad_scores, cb_grad_query_out);
    reconfig_data_format(cb_grad_scores, cb_kt);
    matmul_block_init<kRowMop>(
        cb_kt, cb_grad_scores, /*transpose=*/0, /*ct_dim=*/1U, /*rt_dim=*/block_size, /*kt_dim=*/Bt);
    if (row_seeded) {
        pack_reconfig_l1_acc(1);
    }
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
    if (row_seeded) {
        pack_reconfig_l1_acc(0);
    }
    if (!row_continues) {
        unpacker_fence();
        transpose_packet_in_place();
    }
    cb_push_back(cb_grad_query_out, kRowTiles);
    cb_pop_front(cb_grad_query_seed, kRowTiles);
}

// cb_accum holds exactly kRowTiles pages, so after a push the packer's sequential write position is the slot's start
// again, and wait + pop + reserve rewinds the counters without moving it.
// A resident slot stays reserved across visits; publish it only when the KV copy is complete.
template <bool Resident = false>
void accumulate_column_gradient(
    const uint32_t cb_scores,
    const uint32_t cb_rows,
    const uint32_t cb_accum,
    const bool accumulate,
    const bool skip_masked) {
    if constexpr (Resident) {
        if (!accumulate) {
            cb_reserve_back(cb_accum, kRowTiles);
        }
    } else {
        if (accumulate) {
            cb_wait_front(cb_accum, kRowTiles);
            cb_pop_front(cb_accum, kRowTiles);
        }
        cb_reserve_back(cb_accum, kRowTiles);
    }
    if (accumulate) {
        pack_reconfig_l1_acc(1);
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
                if constexpr (Resident) {
                    pack_tile</*out_of_order_output=*/true>(bi, cb_accum, b * Wt + k0 + bi);
                } else {
                    pack_tile(bi, cb_accum);
                }
            }
            tile_regs_release();
        }
    }
    if (accumulate) {
        pack_reconfig_l1_acc(0);
    }
    if constexpr (!Resident) {
        cb_push_back(cb_accum, kRowTiles);
    }
}

// Stage 3: accumulate resident column gradients in FP32 L1 (dV_j += P'^T @ dO_i, then dK_j += dS'^T @ Q_i).
// accumulate=false on a fresh column start (L1_acc=0 overwrites); true on subsequent rows and GQA carry-ins (L1_acc=1).
// The conditional reconfigs name what the previous step left: dQ's pack target and dO in SrcA (dV's second operand).
template <bool Resident = false>
void update_column_gradients(
    const bool accumulate,
    const bool skip_masked,
    const uint32_t cb_dv_acc = cb_grad_value_accum,
    const uint32_t cb_dk_acc = cb_grad_key_accum) {
    pack_reconfig_data_format(cb_grad_query_out, cb_dv_acc);
    reconfig_data_format(cb_grad_output, cb_attention_weights);
    matmul_block_init<kRowMop>(
        cb_attention_weights, cb_grad_output, /*transpose=*/0, /*ct_dim=*/block_size, /*rt_dim=*/1U, /*kt_dim=*/Bt);
    accumulate_column_gradient<Resident>(cb_attention_weights, cb_grad_output, cb_dv_acc, accumulate, skip_masked);

    pack_reconfig_data_format(cb_dv_acc, cb_dk_acc);
    reconfig_data_format_srca(cb_grad_output, cb_query);
    matmul_block_init<kRowMop>(
        cb_grad_scores, cb_query, /*transpose=*/0, /*ct_dim=*/block_size, /*rt_dim=*/1U, /*kt_dim=*/Bt);
    accumulate_column_gradient<Resident>(cb_grad_scores, cb_query, cb_dk_acc, accumulate, skip_masked);
}

// Stage 0 wrapper: release the previous column's K_j, V_j, K_j^T (allowing writer to load the next column), then wait
// on the new K_j and pre-transpose it to K_j^T while V_j finishes streaming from DRAM on TRID 2.
void begin_column(const bool releases_previous) {
    if (releases_previous) {
        cb_pop_front(cb_key, kRowTiles);
        cb_pop_front(cb_value, kRowTiles);
        cb_pop_front(cb_key_t, kRowTiles);
    }
    transpose_key_block();
}

// Wait for the reader's row packet (Q_i, dO_i) and the writer's column V_j + expanded (hi, lo) statistics.
// dQ_i seed is awaited inside update_grad_query so compute_scores can start before a relayed dQ_i arrives.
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
    cb_reserve_back(cb_slot_release, 1U);
    cb_push_back(cb_slot_release, 1U);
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
    hand_over(cb_grad_value_accum_slot[0], cb_grad_value_out, cb_grad_key_accum, /*scaled=*/true, /*seeded=*/false);
    hand_over(cb_grad_value_accum_slot[1], cb_grad_value_out, cb_grad_value_out, /*scaled=*/true, /*seeded=*/false);
}

void run_dual_column_compute(const uint32_t core, const uint32_t heads) {
    constexpr RelaySchedule sched(kCores, RelayScheduleMode::Causal);
    const uint32_t j0 = sched.pair(core, 0U).j;
    const uint32_t first_switch = sched.first_column_switch(core);
    for (uint32_t n = 0U; n < heads; ++n) {
        const uint32_t flags = get_arg_val<uint32_t>(2U + n);
        const bool carry_in = (flags & kHeadCarryIn) != 0U;
        const bool carry_out = (flags & kHeadCarryOut) != 0U;
        for (uint32_t t = 0U; t <= sched.last_step(); ++t) {
            const auto pair = sched.pair(core, t);
            const uint32_t slot = pair.j == j0 ? 0U : 1U;
            const bool diagonal = sched.is_masked_diagonal(pair);
            const bool skip_masked = Bt > 1U && diagonal;
            const bool first_visit = !carry_in && (t == 0U || t == first_switch);
            if (first_visit) {
                transpose_key_block(cb_key_slot[slot], cb_key_t_slot[slot]);
            }
            wait_packet(cb_value_slot[slot]);
            compute_scores(diagonal, skip_masked, first_visit, cb_key_slot[slot], cb_value_slot[slot]);
            const bool row_seeded = sched.prev_consumer(pair.i, t) != kNoCore || sched.is_later_streak_start(pair.i, t);
            const bool row_continues = sched.next_consumer(pair.i, t) != kNoCore || sched.has_later_active(pair.i, t);
            update_grad_query(row_seeded, row_continues, skip_masked, cb_key_t_slot[slot]);
            update_column_gradients</*Resident=*/true>(
                /*accumulate=*/!first_visit, skip_masked, cb_grad_value_accum_slot[slot], cb_grad_key_accum_slot[slot]);
            release_packet();
        }
        if (!carry_out) {
            handover_dual_column_gradients();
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
        compute_scores(diagonal, skip_masked, column_starts);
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
        const bool column_starts = t == 0U && !pass.k_carry_in;
        wait_packet();
        compute_scores(/*diagonal=*/false, /*skip_masked=*/false, column_starts);
        const bool row_seeded = pass.row_seeded || lin.was_active_before(lin_p, t);
        const bool row_continues =
            pass.row_continues || lin.next_consumer(lin_p, t) != kNoCore || lin.has_later_active(lin_p, t);
        update_grad_query(row_seeded, row_continues, /*skip_masked=*/false);
        update_column_gradients(/*accumulate=*/!column_starts, /*skip_masked=*/false);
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
                    compute_scores(/*diagonal=*/true, /*skip_masked=*/Bt > 1U, /*column_starts=*/true);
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
    cb_wait_front(cb_attn_mask, 1U);

    if constexpr (kMultiPass) {
        run_multi_pass_compute(core, heads);
        return;
    }

    if constexpr (kDualColumn) {
        run_dual_column_compute(core, heads);
        return;
    }

    constexpr RelaySchedule sched(kCores, kMode);
    // Persists across the head loop: when carry_in skips column_starts at t = 0, the carried column keeps its
    // column_seeded = true state from the prior head's revisit so its next swap still merges onto DRAM.
    bool column_seeded = false;
    for (uint32_t n = 0U; n < heads; ++n) {
        // GQA L1 carry-over: query heads sharing one (copy, KV head) unit run back-to-back on this group.
        // seeded: an earlier head wrote partial dK/dV -> merge onto DRAM seeds on column handover.
        // carry_in / carry_out: adjacent head shares this dK/dV copy -> keep resident K/V/K^T/dK/dV in L1.
        const uint32_t flags = get_arg_val<uint32_t>(2U + n);
        const bool seeded = (flags & kHeadSeeded) != 0U;
        const bool carry_in = (flags & kHeadCarryIn) != 0U;
        const bool carry_out = (flags & kHeadCarryOut) != 0U;

        // One block pair per timestep: T + 1 steps on the causal snake or T steps on the full ring.
        for (uint32_t t = 0; t <= sched.last_step(); ++t) {
            const auto pair = sched.pair(core, t);
            const bool diagonal = sched.is_masked_diagonal(pair);
            const bool skip_masked = Bt > 1U && diagonal;

            // Stage 0: on a fresh column (or swap between complementary columns {c, M-c}), transpose K_j -> K_j^T.
            const bool column_starts = (t == 0U && !carry_in) || sched.changes_column(core, t);
            if (column_starts) {
                begin_column(/*releases_previous=*/n > 0U || t > 0U);
                // Column needs DRAM seed merge at handover if a prior GQA query head or earlier visit wrote dK/dV.
                column_seeded = seeded || sched.revisits_column(core, t);
            }

            // Stage 1: recompute transposed P'^T = a * P^T and dS'^T = a * dS^T into score scratch CBs.
            wait_packet();
            compute_scores(diagonal, skip_masked, column_starts);

            // Stage 2: update row packet's dQ_i^T += K_j^T @ dS'^T (transposing back only on row i's final visit).
            // row_seeded: packet already holds partial dQ_i from a neighbor or inter-streak DRAM reload.
            // row_continues: row i will be visited again (forwarded next step or reloaded in a later streak).
            const bool row_seeded =
                sched.prev_consumer(pair.i, t) != kNoCore || sched.is_later_streak_start(pair.i, t);
            const bool row_continues =
                sched.next_consumer(pair.i, t) != kNoCore || sched.has_later_active(pair.i, t);
            update_grad_query(row_seeded, row_continues, skip_masked);

            // Stage 3: accumulate resident column gradients dV_j += P'^T @ dO_i and dK_j += dS'^T @ Q_i in FP32 L1.
            update_column_gradients(/*accumulate=*/!column_starts, skip_masked);

            // Stage 4: if leaving this column next step (or finishing the last GQA query head), rescale dV_j and
            // hand off dV_j, dK_j to the writer for DRAM write-back (merging onto DRAM seed when column_seeded).
            if ((t == sched.last_step() && !carry_out) ||
                (t < sched.last_step() && sched.changes_column(core, t + 1U))) {
                handover_column_gradients(column_seeded);
            }

            // Release the ping-pong row slot so the reader can issue the flow-control credit back to its producer.
            release_packet();
        }
    }
}
