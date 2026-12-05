// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_step2 compute: the serial 2-row GDN decode step (WP1, b2-gdn/WP1_DESIGN.md), derived from
// gdn_step/kernels/compute.cpp (P3 configuration only: batched conv + SiLU on the core's lane rows, early l2 norms).
//
// Per core (one head, `items` lanes): once, the front end of BOTH tokens (row A = the committed token, row B = the
// draft):
//   conv + SiLU of A (window [R0, R1, R2, A]), q/k l2 norms, gates of all lanes; then the same for B (window [R1, R2,
//   A, B], the ring slots and taps stay in L1 for it); per item (lane): the delta rule chained in L1,
//     v_read_A = k_A S0;  S1 = g_A S0 + k_A^T delta_A  (packed to the S1 buffer, handed to the writers at once);  o_A =
//     q_A S1 v_read_B = k_B S1;  S2 = g_B S1 + k_B^T delta_B  (S1 re-read through its exact fp32 copy view); o_B = q_B
//     S2
//   then once per core and token the gated norm.  Numerics are the 1-row kernel's per row (fp32 state, no WY).
// Runtime args: 0 items on this core, 1-2 first / last lane of the core (SiLU rows).

#include <cstdint>

#define REDUCE_OP (PoolType::SUM)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/transpose.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/exp.h"
#include "../../kernels/source_softplus.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "../../kernels/source_reciprocal.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

// footprint mode (b2-gdn/WP1_DESIGN.md section 8): GDN_S2_IN_S0 = S2 is packed over the item's S0 pages (the S0 pages
// are popped after the last read of S2); GDN_OUTG_SHARED = one gated-output CB for both tokens
#ifndef GDN_S2_IN_S0
#define GDN_S2_IN_S0 0
#endif
#ifndef GDN_OUTG_SHARED
#define GDN_OUTG_SHARED 0
#endif

#ifndef GDN_SILU_ROWS
#define GDN_SILU_ROWS 0
#endif
// GDN_ZONES (profiling only, TT_METAL_DEVICE_PROFILER=1): one device zone per phase of the item
#ifndef GDN_ZONES
#define GDN_ZONES 0
#endif
#if GDN_ZONES
#include "api/debug/kernel_profiler.hpp"
#define GDN_ZONE(name) DeviceZoneScopedN(name)
#else
#define GDN_ZONE(name)
#endif
// SiLU (as silu_tile) on the SFPU iterations [skip, skip + count) of one face only: an iteration is two tile rows, and
// the conv's useful rows are the core's own lanes (2-3 rows of 32).  Rows outside the range keep their input.
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en>
inline void calculate_silu_rows(uint32_t skip, uint32_t count) {
    HoistedIf<!is_fp32_dest_acc_en> c0 = EXP_21F_C0, c1 = EXP_21F_C1, c2 = EXP_21F_C2;
    HoistedIf<is_fp32_dest_acc_en> neg_ln2_hi = EXP_FP32_NEG_LN2_HI, p0 = EXP_FP32_P0;
    constexpr float p1 = EXP_FP32_P1;
    for (uint32_t d = 0; d < skip; d++) {
        sfpi::dst_reg++;
    }
    for (uint32_t d = 0; d < count; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat result = x * _sfpu_sigmoid_prgm_<is_fp32_dest_acc_en>(x, c0, c1, c2, neg_ln2_hi, p0, p1);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
    for (uint32_t d = skip + count; d < 8; d++) {
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

using namespace ckernel;

namespace {
// row A (token 0) and shared buffers: the ids of gdn_step
constexpr uint32_t cb_p = 0, cb_s = 1, cb_t = 2, cb_z = 3, cb_ab = 4, cb_dtna = 5, cb_w = 6, cb_state = 7;
constexpr uint32_t cb_mask = 8, cb_scaler = 9, cb_convsum = 10, cb_qkv = 11, cb_sq = 12, cb_stat = 13, cb_unit = 14;
constexpr uint32_t cb_qrow = 15, cb_krow = 16, cb_kcol = 17, cb_beta = 18, cb_decay = 19;
constexpr uint32_t cb_vread = 22, cb_deltab = 23, cb_snew = 24, cb_outs = 25, cb_outg = 26, cb_rs = 27;
// the same L1 as cb_state, but unpacked through the source registers (matmul operand); cb_state itself is copy-only
constexpr uint32_t cb_smm = 28, cb_gall = 29, cb_osend = 30, cb_om = 31;
constexpr uint32_t cb_stateb = 20, cb_smmb = 21, cb_snewb = 32, cb_outsb = 33;
// S1 buffer extra view: exact fp32 copy view of the S1 pages (same allocation as cb_snew / cb_outs)
constexpr uint32_t cb_s1c = 34, cb_s1cb = 35;
// S2 buffer: compute pack / matmul view (cb_snew2) and writer view (cb_outs2), 12-tile part and the OUT_SPLIT tail
constexpr uint32_t cb_snew2 = 36, cb_outs2 = 37, cb_snew2b = 38, cb_outs2b = 39;
// row B
constexpr uint32_t cb_p2 = 40, cb_qkv2 = 41, cb_qrow2 = 42, cb_krow2 = 43, cb_kcol2 = 44, cb_z2 = 45, cb_ab2 = 46,
                   cb_gall2 = 47, cb_decay2 = 48, cb_beta2 = 49, cb_osend2 = 50, cb_om2 = 51;
constexpr uint32_t cb_outg2 = GDN_OUTG_SHARED ? cb_outg : 52;
// The gated norm reuses recurrence buffers of the same format and depth.
constexpr uint32_t cb_nrmw = cb_sq, cb_nrm = cb_unit, cb_sig = cb_vread, cb_sqo = cb_deltab;

// the core's lane rows as SFPU iteration ranges of the top (faces 0, 1) and bottom (faces 2, 3) face rows
uint32_t silu_top_skip = 0, silu_top_count = 8, silu_bottom_skip = 0, silu_bottom_count = 8;
ALWI void set_lane_rows(uint32_t lane_lo, uint32_t lane_hi) {
    // GDN_SILU_ROWS: 1 = an SFPU iteration is two tile rows, 2 = every iteration (sanity: same as silu_tile), 3 = four
    // rows in two iterations (column halves)
    constexpr uint32_t rows_per = GDN_SILU_ROWS == 3 ? 4 : 2, iters_per = GDN_SILU_ROWS == 3 ? 2 : 1;
    silu_top_count = silu_bottom_count = 0;
    if constexpr (GDN_SILU_ROWS == 2) {
        silu_top_count = silu_bottom_count = 8;
        return;
    }
    if (lane_lo < 16) {
        const uint32_t hi = lane_hi < 15 ? lane_hi : 15;
        silu_top_skip = (lane_lo / rows_per) * iters_per;
        silu_top_count = ((hi / rows_per) + 1) * iters_per - silu_top_skip;
    }
    if (lane_hi >= 16) {
        const uint32_t lo = lane_lo > 16 ? lane_lo - 16 : 0;
        silu_bottom_skip = (lo / rows_per) * iters_per;
        silu_bottom_count = (((lane_hi - 16) / rows_per) + 1) * iters_per - silu_bottom_skip;
    }
}
// silu_tile on the core's lane rows only when GDN_SILU_ROWS, else the stock full tile
ALWI void silu_rows_tile(uint32_t idst) {
    if constexpr (GDN_SILU_ROWS) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            [face = 0u]() mutable {
                const bool top = face < 2;
                const uint32_t count = top ? silu_top_count : silu_bottom_count;
                if (count) {
                    sfpu::calculate_silu_rows<true>(top ? silu_top_skip : silu_bottom_skip, count);
                }
                ++face;
            },
            idst,
            VectorMode::RC)));
    } else {
        silu_tile(idst);
    }
}

constexpr uint32_t head_tiles = 4;  // 128 / 32
constexpr uint32_t qkv_tiles = 12;  // q, k, v x head_tiles
constexpr uint32_t head_state_tiles = 16;
// The last GDN_STATE_SPLIT_TILES tiles of each item's S0 arrive on a second CB (read by the reader RISC on NoC 1); the
// first head_state_tiles - GDN_STATE_SPLIT_TILES on cb_state (read by the writer RISC on NoC 0)
#ifndef GDN_STATE_SPLIT_TILES
#define GDN_STATE_SPLIT_TILES 0
#endif
#ifndef GDN_OUT_SPLIT_TILES
#define GDN_OUT_SPLIT_TILES 0
#endif
constexpr uint32_t split_tiles = GDN_STATE_SPLIT_TILES, state_a_tiles = head_state_tiles - split_tiles;
// the S0 tile t of the item: its CB (copy view / matmul view) and its index in that CB
ALWI uint32_t state_cb(uint32_t t) { return t < state_a_tiles ? cb_state : cb_stateb; }
ALWI uint32_t smm_cb(uint32_t t) { return t < state_a_tiles ? cb_smm : cb_smmb; }
ALWI uint32_t state_idx(uint32_t t) { return t < state_a_tiles ? t : t - state_a_tiles; }
ALWI void state_wait() {
    CircularBuffer(cb_state).wait_front(state_a_tiles);
    if constexpr (split_tiles) {
        CircularBuffer(cb_stateb).wait_front(split_tiles);
    }
}
ALWI void state_pop() {
    CircularBuffer(cb_state).pop_front(state_a_tiles);
    if constexpr (split_tiles) {
        CircularBuffer(cb_stateb).pop_front(split_tiles);
    }
}
// New state S1 / S2: the last GDN_OUT_SPLIT_TILES tiles go out on a second CB set (written to DRAM by the reader RISC
// on NoC 1), the others on the first (writer RISC, NoC 0).  Per stage (0 = S1, 1 = S2) three views of one allocation:
// cb_snew* (the packer's / the matmul view), cb_outs* (the writers' view), and for S1 only cb_s1c* (the exact fp32 copy
// view row B's update reads).
constexpr uint32_t out_split = GDN_OUT_SPLIT_TILES, snew_a_tiles = head_state_tiles - out_split;
ALWI uint32_t snew_cb(uint32_t stage, uint32_t t) {
    return t < snew_a_tiles ? (stage ? cb_snew2 : cb_snew) : (stage ? cb_snew2b : cb_snewb);
}
ALWI uint32_t snew_idx(uint32_t t) { return t < snew_a_tiles ? t : t - snew_a_tiles; }
ALWI uint32_t s1c_cb(uint32_t t) { return t < snew_a_tiles ? cb_s1c : cb_s1cb; }
ALWI void new_state_reserve(uint32_t stage) {
    CircularBuffer(stage ? cb_outs2 : cb_outs)
        .reserve_back(snew_a_tiles);  // the writers have drained the previous item's state
    CircularBuffer(stage ? cb_snew2 : cb_snew).reserve_back(snew_a_tiles);
    if constexpr (out_split) {
        CircularBuffer(stage ? cb_outs2b : cb_outsb).reserve_back(out_split);
        CircularBuffer(stage ? cb_snew2b : cb_snewb).reserve_back(out_split);
    }
}
// the packed tiles become visible to the matmul views, and are handed to the writers at once (they only read them)
ALWI void new_state_push(uint32_t stage) {
    CircularBuffer(stage ? cb_snew2 : cb_snew).push_back(snew_a_tiles);
    CircularBuffer(stage ? cb_outs2 : cb_outs).push_back(snew_a_tiles);
    if constexpr (out_split) {
        CircularBuffer(stage ? cb_snew2b : cb_snewb).push_back(out_split);
        CircularBuffer(stage ? cb_outs2b : cb_outsb).push_back(out_split);
    }
}
ALWI void new_state_wait(uint32_t stage) {
    CircularBuffer(stage ? cb_snew2 : cb_snew).wait_front(snew_a_tiles);
    if constexpr (out_split) {
        CircularBuffer(stage ? cb_snew2b : cb_snewb).wait_front(out_split);
    }
}
ALWI void new_state_pop(uint32_t stage) {  // the compute's own views only; the writers pop theirs
    CircularBuffer(stage ? cb_snew2 : cb_snew).pop_front(snew_a_tiles);
    if constexpr (out_split) {
        CircularBuffer(stage ? cb_snew2b : cb_snewb).pop_front(out_split);
    }
}
// S1's exact fp32 copy view (same bytes as the pages just packed into cb_snew / cb_snewb)
ALWI void s1_copy_view_wait() {
    CircularBuffer(cb_s1c).reserve_back(snew_a_tiles);
    CircularBuffer(cb_s1c).push_back(snew_a_tiles);
    CircularBuffer(cb_s1c).wait_front(snew_a_tiles);
    if constexpr (out_split) {
        CircularBuffer(cb_s1cb).reserve_back(out_split);
        CircularBuffer(cb_s1cb).push_back(out_split);
        CircularBuffer(cb_s1cb).wait_front(out_split);
    }
}
ALWI void s1_copy_view_pop() {
    CircularBuffer(cb_s1c).pop_front(snew_a_tiles);
    if constexpr (out_split) {
        CircularBuffer(cb_s1cb).pop_front(out_split);
    }
}
constexpr uint32_t eps_bits = 0x358637BD;       // 1e-6f: l2 norm eps and RMS_NORM_EPS
constexpr uint32_t qk_scale_bits = 0x3DB504F3;  // 128^-0.5
constexpr uint32_t one_bits = 0x3F800000, twenty_bits = 0x41A00000;

// conv[t] = silu(bf16(sum_i window_i[t] * tap_i[t])) for the 12 q/k/v tiles of token A (window = R0 R1 R2 | A: cb_s
// tile-major 3t + i, cb_p) or token B (window = R1 R2 | A B: cb_s 3t + 1, 3t + 2, cb_p, cb_p2); taps broadcast row 0
// (cb_t tile-major 4t + i).  Batches of 4 tiles (one DST section for the taps, one for the SiLU).  The reader pushes
// the inputs per tile (and row B's cb_p2 as a whole); the op sequence per DST tile is the oldest tap first, as in
// gdn_step.  cb_p / cb_s / cb_t are NOT popped here (row B reads them again).
template <bool row_b>
ALWI void conv_silu(uint32_t t_begin, uint32_t t_end) {
    constexpr uint32_t batch = 4;
    constexpr uint32_t cb_dst = row_b ? cb_qkv2 : cb_qkv;
    for (uint32_t t0 = t_begin; t0 < t_end; t0 += batch) {
        CircularBuffer(row_b ? cb_p2 : cb_p).wait_front(t0 + batch);
        CircularBuffer(cb_s).wait_front(3 * (t0 + batch));
        CircularBuffer(cb_t).wait_front(4 * (t0 + batch));
        tile_regs_acquire();
        reconfig_data_format(cb_s, cb_t);
        mul_bcast_rows_init(cb_s, cb_t);
        for (uint32_t u = 0; u < batch; ++u) {
            if constexpr (row_b) {
                mul_tiles_bcast_rows(cb_s, cb_t, 3 * (t0 + u) + 1, 4 * (t0 + u) + 0, u);  // R1 * tap 0
                mul_tiles_bcast_rows(cb_s, cb_t, 3 * (t0 + u) + 2, 4 * (t0 + u) + 1, u);  // R2 * tap 1
            } else {
                for (uint32_t tap = 0; tap < 3; ++tap) {
                    mul_tiles_bcast_rows(
                        cb_s, cb_t, 3 * (t0 + u) + tap, 4 * (t0 + u) + tap, u);  // R0 R1 R2 * taps 0..2
                }
            }
        }
        reconfig_data_format(cb_p, cb_t);
        mul_bcast_rows_init(cb_p, cb_t);
        for (uint32_t u = 0; u < batch; ++u) {
            mul_tiles_bcast_rows(
                cb_p, cb_t, t0 + u, 4 * (t0 + u) + (row_b ? 2 : 3), u);  // A * tap 3 (row A) / tap 2 (row B)
        }
        if constexpr (row_b) {
            reconfig_data_format(cb_p2, cb_t);
            mul_bcast_rows_init(cb_p2, cb_t);
            for (uint32_t u = 0; u < batch; ++u) {
                mul_tiles_bcast_rows(cb_p2, cb_t, t0 + u, 4 * (t0 + u) + 3, u);  // B * tap 3
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        CircularBuffer(cb_convsum).reserve_back(batch);
        pack_reconfig_data_format(cb_convsum);
        for (uint32_t u = 0; u < batch; ++u) {
            pack_tile(u, cb_convsum);
        }
        CircularBuffer(cb_convsum).push_back(batch);
        tile_regs_release();

        CircularBuffer(cb_convsum).wait_front(batch);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_convsum);
        copy_init(cb_convsum);
        for (uint32_t u = 0; u < batch; ++u) {
            copy_tile(cb_convsum, u, u);
        }
        silu_tile_init();
        for (uint32_t u = 0; u < batch; ++u) {
            silu_rows_tile(u);
        }
        tile_regs_commit();
        tile_regs_wait();
        CircularBuffer(cb_dst).reserve_back(batch);
        pack_reconfig_data_format(cb_dst);
        for (uint32_t u = 0; u < batch; ++u) {
            pack_tile(u, cb_dst);
        }
        CircularBuffer(cb_dst).push_back(batch);
        tile_regs_release();
        CircularBuffer(cb_convsum).pop_front(batch);
    }
}

// unit = x * rsqrt(sum(x*x) + eps) in the oracle's bf16 chain (x = the conv'd tiles base.. of cb_in); the fp32 copy of
// unit -> out_cb.
ALWI void l2_norm(uint32_t cb_in, uint32_t base, uint32_t out_cb) {
    reconfig_data_format(cb_in, cb_in);
    mul_init(cb_in, cb_in);
    pack_reconfig_data_format(cb_sq);
    CircularBuffer(cb_sq).reserve_back(head_tiles);
    tile_regs_acquire();
    for (uint32_t t = 0; t < head_tiles; ++t) {
        mul_tiles(cb_in, cb_in, base + t, base + t, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < head_tiles; ++t) {
        pack_tile(t, cb_sq);
    }
    tile_regs_release();
    CircularBuffer(cb_sq).push_back(head_tiles);

    CircularBuffer(cb_sq).wait_front(head_tiles);
    reconfig_data_format(cb_scaler, cb_sq);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, cb_stat);
    pack_reconfig_data_format(cb_stat);
    tile_regs_acquire();
    for (uint32_t t = 0; t < head_tiles; ++t) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, t, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_stat).reserve_back(1);
    pack_tile(0, cb_stat);
    CircularBuffer(cb_stat).push_back(1);
    tile_regs_release();
    reduce_uninit();
    CircularBuffer(cb_sq).pop_front(head_tiles);

    // + eps -> bf16, then rsqrt -> bf16
    for (uint32_t step = 0; step < 2; ++step) {
        CircularBuffer(cb_stat).wait_front(1);
        reconfig_data_format_srca(cb_stat);
        copy_init(cb_stat);
        if (step == 0) {
            binop_with_scalar_tile_init();
        } else {
            sqrt_tile_init();
            qwen38_recip_tile_init();
        }
        tile_regs_acquire();
        copy_tile(cb_stat, 0, 0);
        if (step == 0) {
            add_unary_tile(0, eps_bits);
        } else {
            sqrt_tile(0);
            qwen38_recip_tile(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        CircularBuffer(cb_stat).reserve_back(1);
        pack_tile(0, cb_stat);
        CircularBuffer(cb_stat).push_back(1);
        tile_regs_release();
        CircularBuffer(cb_stat).pop_front(1);
    }

    CircularBuffer(cb_stat).wait_front(1);
    reconfig_data_format(cb_in, cb_stat);
    mul_bcast_cols_init(cb_in, cb_stat);
    pack_reconfig_data_format(cb_unit);
    CircularBuffer(cb_unit).reserve_back(head_tiles);
    tile_regs_acquire();
    for (uint32_t t = 0; t < head_tiles; ++t) {
        mul_tiles_bcast_cols(cb_in, cb_stat, base + t, 0, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < head_tiles; ++t) {
        pack_tile(t, cb_unit);
    }
    tile_regs_release();
    CircularBuffer(cb_unit).push_back(head_tiles);
    CircularBuffer(cb_stat).pop_front(1);

    CircularBuffer(cb_unit).wait_front(head_tiles);
    reconfig_data_format_srca(cb_unit);
    copy_init(cb_unit);
    pack_reconfig_data_format(out_cb);
    CircularBuffer(out_cb).reserve_back(head_tiles);
    tile_regs_acquire();
    for (uint32_t t = 0; t < head_tiles; ++t) {
        copy_tile(cb_unit, t, t);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < head_tiles; ++t) {
        pack_tile(t, out_cb);
    }
    tile_regs_release();
    CircularBuffer(out_cb).push_back(head_tiles);
    CircularBuffer(cb_unit).pop_front(head_tiles);
}

// decay = exp(neg_exp_A * softplus(a + dt_bias)) and beta = bf16(sigmoid(b)) of every lane at once as full tiles (the
// head's values are in column `head` of a / b); the reader copies one lane's element into the item's decay / beta
// tiles.  dt_bias / -exp(A) (cb_dtna) are shared by both tokens and popped by the second call.
ALWI void gates_all(uint32_t ab, uint32_t gall, bool pop_dtna) {
    CircularBuffer(ab).wait_front(2);
    CircularBuffer(cb_dtna).wait_front(2);
    CircularBuffer(gall).reserve_back(2);

    tile_regs_acquire();
    reconfig_data_format_srca(ab);
    copy_init(ab);
    copy_tile(ab, 0, 0);
    reconfig_data_format_srca(cb_dtna);
    copy_init(cb_dtna);
    copy_tile(cb_dtna, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    softplus_tile_init();
    qwen38_softplus_tile(0, one_bits, one_bits, twenty_bits);
    copy_tile(cb_dtna, 1, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    exp_tile_init<false>();
    exp_tile<false>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(gall);
    pack_tile(0, gall);
    tile_regs_release();

    tile_regs_acquire();
    reconfig_data_format_srca(ab);
    copy_init(ab);
    copy_tile(ab, 1, 0);
    sigmoid_tile_init<false>();
    sigmoid_tile<VectorMode::RC, false>(0);
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_stat).reserve_back(1);
    pack_reconfig_data_format(cb_stat);
    pack_tile(0, cb_stat);
    CircularBuffer(cb_stat).push_back(1);
    tile_regs_release();

    CircularBuffer(cb_stat).wait_front(1);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_stat);
    copy_init(cb_stat);
    copy_tile(cb_stat, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(gall);
    pack_tile(0, gall);
    tile_regs_release();
    CircularBuffer(cb_stat).pop_front(1);
    CircularBuffer(gall).push_back(2);
    CircularBuffer(ab).pop_front(2);
    if (pop_dtna) {
        CircularBuffer(cb_dtna).pop_front(2);
    }
}

// v_read = k S for the item's state in the matmul views of `stage` (-1: S0's cb_smm / cb_smmb views, 0: S1's cb_snew
// views); the four result tiles to cb_vread.
ALWI void read_k(uint32_t krow, int stage) {
    pack_reconfig_data_format(cb_vread);
    reconfig_data_format<SrcOrder::Reverse>(krow, stage < 0 ? cb_smm : cb_snew);
    matmul_init(krow, stage < 0 ? cb_smm : cb_snew);
    tile_regs_acquire();
    for (uint32_t j = 0; j < head_tiles; ++j) {
        for (uint32_t i = 0; i < head_tiles; ++i) {
            const uint32_t t = i * head_tiles + j;
            matmul_tiles(krow, stage < 0 ? smm_cb(t) : snew_cb(0, t), i, stage < 0 ? state_idx(t) : snew_idx(t), j);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_vread).reserve_back(head_tiles);
    for (uint32_t j = 0; j < head_tiles; ++j) {
        pack_tile(j, cb_vread);
    }
    CircularBuffer(cb_vread).push_back(head_tiles);
    tile_regs_release();
}

// delta_b = ((v - g * v_read) * mask) * beta of the item's lane (v = the token's v tiles `cb_v`); cb_vread consumed.
ALWI void delta_b(uint32_t cb_v, uint32_t decay, uint32_t beta) {
    CircularBuffer(cb_vread).wait_front(head_tiles);
    pack_reconfig_data_format(cb_deltab);
    CircularBuffer(cb_deltab).reserve_back(head_tiles);
    for (uint32_t j = 0; j < head_tiles; ++j) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_vread);
        copy_init(cb_vread);
        copy_tile(cb_vread, j, 1);
        copy_tile(decay, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        reconfig_data_format_srca(cb_v);
        copy_init(cb_v);
        copy_tile(cb_v, j, 0);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        reconfig_data_format_srca(cb_mask);
        copy_init(cb_mask);
        copy_tile(cb_mask, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        reconfig_data_format_srca(beta);
        copy_init(beta);
        copy_tile(beta, 0, 1);
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_deltab);
        tile_regs_release();
    }
    CircularBuffer(cb_deltab).push_back(head_tiles);
    CircularBuffer(cb_vread).pop_front(head_tiles);
}

// k^T tiles of a token's normalised k rows (the head's, built once per core)
ALWI void build_kcol(uint32_t krow, uint32_t kcol) {
    reconfig_data_format_srca(krow);
    transpose_init(krow);
    pack_reconfig_data_format(kcol);
    CircularBuffer(kcol).reserve_back(head_tiles);
    for (uint32_t i = 0; i < head_tiles; ++i) {
        tile_regs_acquire();
        transpose_tile(krow, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, kcol);
        tile_regs_release();
    }
    CircularBuffer(kcol).push_back(head_tiles);
}

// S_new = g S + k^T delta_b in one pass (copy, SFPU multiply, matmul-accumulate, pack), 3 state tiles per DST section
// (slot 3 holds the decay): tile t = (i, j) = (t / 4, t % 4).  stage 0: S = S0 (cb_state / cb_stateb copy views),
// packed to the S1 buffer; stage 1: S = S1 (cb_s1c / cb_s1cb copy views, the pages stage 0 packed), packed to the S2
// buffer.
template <uint32_t stage>
ALWI void update_state(uint32_t decay, uint32_t kcol) {
    pack_reconfig_data_format(cb_snew);
    for (uint32_t t0 = 0; t0 < head_state_tiles; t0 += 3) {
        const uint32_t n = head_state_tiles - t0 < 3 ? head_state_tiles - t0 : 3;
        tile_regs_acquire();
        const uint32_t first_in = stage == 0 ? state_cb(t0) : s1c_cb(t0);
        reconfig_data_format_srca(first_in);
        copy_init(first_in);
        for (uint32_t s = 0; s < n; ++s) {
            const uint32_t t = t0 + s;
            // both CBs of a view pair have the same format
            copy_tile(stage == 0 ? state_cb(t) : s1c_cb(t), stage == 0 ? state_idx(t) : snew_idx(t), s);
        }
        copy_tile(decay, 0, 3);
        mul_binary_tile_init();
        for (uint32_t s = 0; s < n; ++s) {
            mul_binary_tile(s, 3, s);
        }
        reconfig_data_format<SrcOrder::Reverse>(kcol, cb_deltab);
        matmul_init(kcol, cb_deltab);
        for (uint32_t s = 0; s < n; ++s) {
            matmul_tiles(kcol, cb_deltab, (t0 + s) / head_tiles, (t0 + s) % head_tiles, s);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t s = 0; s < n; ++s) {
            pack_tile(s, snew_cb(stage, t0 + s));
        }
        tile_regs_release();
    }
}

// o = (q S_new) * 128^-0.5 from the S views (stage 0: S1's cb_snew, stage 1: S2's cb_snew2), four tiles to `osend`.
template <uint32_t stage>
ALWI void read_out(uint32_t qrow, uint32_t osend) {
    constexpr uint32_t first = stage ? cb_snew2 : cb_snew;
    reconfig_data_format<SrcOrder::Reverse>(qrow, first);
    matmul_init(qrow, first);
    pack_reconfig_data_format(osend);
    tile_regs_acquire();
    for (uint32_t j = 0; j < head_tiles; ++j) {
        for (uint32_t i = 0; i < head_tiles; ++i) {
            matmul_tiles(qrow, snew_cb(stage, i * head_tiles + j), i, snew_idx(i * head_tiles + j), j);
        }
    }
    binop_with_scalar_tile_init();
    for (uint32_t j = 0; j < head_tiles; ++j) {
        mul_unary_tile(j, qk_scale_bits);
    }
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(osend).reserve_back(head_tiles);
    for (uint32_t j = 0; j < head_tiles; ++j) {
        pack_tile(j, osend);
    }
    CircularBuffer(osend).push_back(head_tiles);
    tile_regs_release();
}

// The items of one core share a head: both tokens' v, q and k^T tiles (cb_qkv / cb_qkv2 v part, cb_qrow*, cb_kcol*) are
// built by the first item and kept until the last (`first` / `last`).  Per item and token, with g = decay:
//   v_read = g (k S);  delta_b = ((v - v_read) * mask) * beta;  S_new = g S + k^T delta_b;  o = (q S_new) * 128^-0.5
// where row A starts from S0 (read from DRAM slot sel) and row B from S1 (still in L1).
ALWI void recurrence(bool first, bool last) {
    state_wait();
    CircularBuffer(cb_decay).wait_front(1);
    CircularBuffer(cb_beta).wait_front(1);
    CircularBuffer(cb_decay2).wait_front(1);
    CircularBuffer(cb_beta2).wait_front(1);
    CircularBuffer(cb_mask).wait_front(1);
    CircularBuffer(cb_krow).wait_front(head_tiles);
    CircularBuffer(cb_qrow).wait_front(head_tiles);
    CircularBuffer(cb_qkv).wait_front(head_tiles);  // v of A
    CircularBuffer(cb_krow2).wait_front(head_tiles);
    CircularBuffer(cb_qrow2).wait_front(head_tiles);
    CircularBuffer(cb_qkv2).wait_front(head_tiles);  // v of B

    // ---- row A: the matmul view of the S0 tiles the writers pushed (same bytes)
    CircularBuffer(cb_smm).reserve_back(state_a_tiles);
    CircularBuffer(cb_smm).push_back(state_a_tiles);
    CircularBuffer(cb_smm).wait_front(state_a_tiles);
    if constexpr (split_tiles) {
        CircularBuffer(cb_smmb).reserve_back(split_tiles);
        CircularBuffer(cb_smmb).push_back(split_tiles);
        CircularBuffer(cb_smmb).wait_front(split_tiles);
    }
    {
        GDN_ZONE("rA_rk");
        read_k(cb_krow, -1);
    }
    CircularBuffer(cb_smm).pop_front(state_a_tiles);
    if constexpr (split_tiles) {
        CircularBuffer(cb_smmb).pop_front(split_tiles);
    }
    {
        GDN_ZONE("rA_prep");
        delta_b(cb_qkv, cb_decay, cb_beta);
    }
    if (first) {
        build_kcol(cb_krow, cb_kcol);
        build_kcol(cb_krow2, cb_kcol2);
    }

    CircularBuffer(cb_kcol).wait_front(head_tiles);
    CircularBuffer(cb_deltab).wait_front(head_tiles);
    {
        GDN_ZONE("rA_upd");
        new_state_reserve(0);
        update_state<0>(cb_decay, cb_kcol);
        new_state_push(0);
    }  // S1 visible to the compute's matmul views and to the writers
    CircularBuffer(cb_deltab).pop_front(head_tiles);
    if constexpr (!GDN_S2_IN_S0) {
        state_pop();  // S0's pages are free: the writer RISC prefetches the next item's state into them
    }
    CircularBuffer(cb_decay).pop_front(1);
    CircularBuffer(cb_beta).pop_front(1);

    // o_A = q_A S1
    {
        GDN_ZONE("rA_out");
        new_state_wait(0);
        read_out<0>(cb_qrow, cb_osend);
    }

    // ---- row B: v_read = k_B S1 (matmul view), delta, then S2 = g_B S1 + k_B^T delta_B from S1's exact copy view
    {
        GDN_ZONE("rB_rk");
        read_k(cb_krow2, 0);
    }
    {
        GDN_ZONE("rB_prep");
        delta_b(cb_qkv2, cb_decay2, cb_beta2);
    }
    s1_copy_view_wait();
    CircularBuffer(cb_kcol2).wait_front(head_tiles);
    CircularBuffer(cb_deltab).wait_front(head_tiles);
    {
        GDN_ZONE("rB_upd");
        new_state_reserve(1);
        update_state<1>(cb_decay2, cb_kcol2);
        new_state_push(1);
    }
    s1_copy_view_pop();
    new_state_pop(0);  // the compute's S1 views; the writers hold theirs until they have written S1 to DRAM
    CircularBuffer(cb_deltab).pop_front(head_tiles);
    CircularBuffer(cb_decay2).pop_front(1);
    CircularBuffer(cb_beta2).pop_front(1);
    CircularBuffer(cb_mask).pop_front(1);

    // o_B = q_B S2
    {
        GDN_ZONE("rB_out");
        new_state_wait(1);
        read_out<1>(cb_qrow2, cb_osend2);
    }
    new_state_pop(1);
    if constexpr (GDN_S2_IN_S0) {
        state_pop();  // S0's pages (now S2's too) are free: the writer prefetches the item GDN_DEPTH_IN ahead into them
    }

    if (last) {
        CircularBuffer(cb_krow).pop_front(head_tiles);
        CircularBuffer(cb_qrow).pop_front(head_tiles);
        CircularBuffer(cb_qkv).pop_front(head_tiles);
        CircularBuffer(cb_kcol).pop_front(head_tiles);
        CircularBuffer(cb_krow2).pop_front(head_tiles);
        CircularBuffer(cb_qrow2).pop_front(head_tiles);
        CircularBuffer(cb_qkv2).pop_front(head_tiles);
        CircularBuffer(cb_kcol2).pop_front(head_tiles);
    }
}

// gated = bf16(bf16(w * bf16(o * rsqrt(mean(o^2) + eps))) * sigmoid(z)) for one token: o rows merged by the writer in
// `obf`, z rows in `z`, result to `outg`.  The norm weights (cb_w) are shared and never popped.
ALWI void gated_norm(uint32_t obf, uint32_t z, uint32_t outg) {
    CircularBuffer(obf).wait_front(head_tiles);
    CircularBuffer(cb_w).wait_front(head_tiles);
    CircularBuffer(z).wait_front(head_tiles);

    reconfig_data_format(obf, obf);
    mul_init(obf, obf);
    pack_reconfig_data_format(cb_sqo);
    CircularBuffer(cb_sqo).reserve_back(head_tiles);
    tile_regs_acquire();
    for (uint32_t j = 0; j < head_tiles; ++j) {
        mul_tiles(obf, obf, j, j, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < head_tiles; ++j) {
        pack_tile(j, cb_sqo);
    }
    tile_regs_release();
    CircularBuffer(cb_sqo).push_back(head_tiles);

    CircularBuffer(cb_sqo).wait_front(head_tiles);
    reconfig_data_format(cb_scaler, cb_sqo);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sqo, cb_scaler, cb_rs);
    pack_reconfig_data_format(cb_rs);
    binop_with_scalar_tile_init();
    sqrt_tile_init();
    qwen38_recip_tile_init();
    tile_regs_acquire();
    for (uint32_t j = 0; j < head_tiles; ++j) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sqo, cb_scaler, j, 1, 0);
    }
    add_unary_tile(0, eps_bits);
    sqrt_tile(0);
    qwen38_recip_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_rs).reserve_back(1);
    pack_tile(0, cb_rs);
    CircularBuffer(cb_rs).push_back(1);
    tile_regs_release();
    reduce_uninit();
    CircularBuffer(cb_sqo).pop_front(head_tiles);

    CircularBuffer(cb_rs).wait_front(1);
    reconfig_data_format(obf, cb_rs);
    mul_bcast_cols_init(obf, cb_rs);
    pack_reconfig_data_format(cb_nrm);
    CircularBuffer(cb_nrm).reserve_back(head_tiles);
    tile_regs_acquire();
    for (uint32_t j = 0; j < head_tiles; ++j) {
        mul_tiles_bcast_cols(obf, cb_rs, j, 0, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < head_tiles; ++j) {
        pack_tile(j, cb_nrm);
    }
    tile_regs_release();
    CircularBuffer(cb_nrm).push_back(head_tiles);
    CircularBuffer(cb_rs).pop_front(1);
    CircularBuffer(obf).pop_front(head_tiles);

    CircularBuffer(cb_nrm).wait_front(head_tiles);
    reconfig_data_format(cb_nrm, cb_w);
    mul_bcast_rows_init(cb_nrm, cb_w);
    pack_reconfig_data_format(cb_nrmw);
    CircularBuffer(cb_nrmw).reserve_back(head_tiles);
    tile_regs_acquire();
    for (uint32_t j = 0; j < head_tiles; ++j) {
        mul_tiles_bcast_rows(cb_nrm, cb_w, j, j, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < head_tiles; ++j) {
        pack_tile(j, cb_nrmw);
    }
    tile_regs_release();
    CircularBuffer(cb_nrmw).push_back(head_tiles);
    CircularBuffer(cb_nrm).pop_front(head_tiles);

    reconfig_data_format_srca(z);
    copy_init(z);
    sigmoid_tile_init<false>();
    pack_reconfig_data_format(cb_sig);
    CircularBuffer(cb_sig).reserve_back(head_tiles);
    tile_regs_acquire();
    for (uint32_t j = 0; j < head_tiles; ++j) {
        copy_tile(z, j, j);
    }
    for (uint32_t j = 0; j < head_tiles; ++j) {
        sigmoid_tile<VectorMode::RC, false>(j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < head_tiles; ++j) {
        pack_tile(j, cb_sig);
    }
    tile_regs_release();
    CircularBuffer(cb_sig).push_back(head_tiles);
    CircularBuffer(z).pop_front(head_tiles);

    CircularBuffer(cb_nrmw).wait_front(head_tiles);
    CircularBuffer(cb_sig).wait_front(head_tiles);
    pack_reconfig_data_format(outg);
    CircularBuffer(outg).reserve_back(head_tiles);
    mul_binary_tile_init();
    for (uint32_t j = 0; j < head_tiles; ++j) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_nrmw);
        copy_init(cb_nrmw);
        copy_tile(cb_nrmw, j, 0);
        reconfig_data_format_srca(cb_sig);
        copy_init(cb_sig);
        copy_tile(cb_sig, j, 1);
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, outg);
        tile_regs_release();
    }
    CircularBuffer(outg).push_back(head_tiles);
    CircularBuffer(cb_nrmw).pop_front(head_tiles);
    CircularBuffer(cb_sig).pop_front(head_tiles);
}
}  // namespace

void kernel_main() {
    const uint32_t items = get_arg_val<uint32_t>(0);
    if constexpr (GDN_SILU_ROWS) {
        set_lane_rows(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2));
    }
    compute_kernel_hw_startup(cb_s, cb_t, cb_convsum);

    for (uint32_t item = 0; item < items; ++item) {
        const bool first = item == 0, last = item + 1 == items;
        if (first) {
            CircularBuffer(cb_p).wait_front(1);  // the first tile's group; the conv waits for the rest tile by tile
            CircularBuffer(cb_s).wait_front(3);
            CircularBuffer(cb_t).wait_front(4);
            // token A: the conv of the q/k tiles, then their l2 norms while the reader is still fetching the v tiles'
            // inputs, then the conv of the v tiles; the gates; token B the same
            {
                GDN_ZONE("A_front");
                conv_silu<false>(0, 2 * head_tiles);
                CircularBuffer(cb_scaler).wait_front(2);  // reader-built: tile 0 = 1.0 (sums), tile 1 = 1/128 (means)
                CircularBuffer(cb_qkv).wait_front(2 * head_tiles);
                l2_norm(cb_qkv, 0, cb_qrow);
                l2_norm(cb_qkv, head_tiles, cb_krow);
                CircularBuffer(cb_qkv).pop_front(2 * head_tiles);
                conv_silu<false>(2 * head_tiles, qkv_tiles);
                gates_all(cb_ab, cb_gall, false);
            }
            {
                GDN_ZONE("B_front");
                conv_silu<true>(0, 2 * head_tiles);
                CircularBuffer(cb_qkv2).wait_front(2 * head_tiles);
                l2_norm(cb_qkv2, 0, cb_qrow2);
                l2_norm(cb_qkv2, head_tiles, cb_krow2);
                CircularBuffer(cb_qkv2).pop_front(2 * head_tiles);
                conv_silu<true>(2 * head_tiles, qkv_tiles);
                gates_all(cb_ab2, cb_gall2, true);
            }
            CircularBuffer(cb_p).pop_front(qkv_tiles);
            CircularBuffer(cb_p2).pop_front(qkv_tiles);
            CircularBuffer(cb_s).pop_front(3 * qkv_tiles);
            CircularBuffer(cb_t).pop_front(4 * qkv_tiles);
        }

        recurrence(first, last);
        if (last) {  // the o rows of all the core's lanes were merged into cb_om / cb_om2 by the writer
            GDN_ZONE("gnorm");
            gated_norm(cb_om, cb_z, cb_outg);
            gated_norm(cb_om2, cb_z2, cb_outg2);
        }
    }
}
