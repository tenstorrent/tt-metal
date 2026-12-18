// SPDX-License-Identifier: Apache-2.0
// Combine stage (NemoChonk latent shortcut MoE, ARCH.md §5.4), reusable inside a fused program.
//
//   r_chip = sum_i y_i                 (the expert workers' fp32 partials [768], routing weights already folded in)
//   r      = sum_c r_chip(c)           (cross-chip all-reduce; every chip sums the 4 chip partials in chip order,
//                                       so all chips get bit-identical r)
//   rn     = r * rsqrt(mean(r^2) + 1e-5) * g      (routed_expert_norm), bf16 -> up-proj input
//
// Vector format: a [768] vector is 24 [1,32] tiles back to back (fp32: 3 KB, bf16: 1.5 KB). The combine core views
// such a vector as ONE 32x32 tile (fp32 4 KB / bf16 2 KB) whose first 768 elements in memory order are the vector:
// eltwise ops do not care about the element order, and faces 0..2 hold the 768 values. The 4th face (last 1 KB fp32)
// of every input slot must be zero (the stage's owner zeroes the slots once; producers write only 3 KB).
//
// TRISC (needs fp32_dest_acc_en, HiFi4):
//   combine_local<cb_part, cb_out>(n)          n (even) partial tiles of cb_part -> 1 fp32 tile to cb_out
//   combine_chips_norm<...>(n_chips)           cb_chips (n_chips fp32 tiles, chip order) -> cb_r (fp32 r),
//                                              cb_rn (bf16 rn), using cb_sq/cb_s scratch, cb_scaler, cb_g
// cb_scaler: bf16 32x32 reduce scaler tile of 1.0 (first row of each face), cb_g: fp32 tile of the norm weight
// (768 values, 4th face 0); both are waited for and never popped (persistent).
#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"

namespace nemo_moe {
using namespace ckernel;

constexpr uint32_t LATENT = 768;
constexpr uint32_t F32_ONE_768TH = 0x3AAAAAABu;  // fp32(1/768)
constexpr uint32_t F32_EPS = 0x3727C5ACu;        // fp32(1e-5)

template <uint32_t cb_part, uint32_t cb_out>
ALWI void combine_local(uint32_t n) {
    cb_wait_front(cb_part, n);
    cb_reserve_back(cb_out, 1);
    reconfig_data_format(cb_part, cb_part);
    pack_reconfig_data_format(cb_out);
    add_init(cb_part, cb_part, true);
    tile_regs_acquire();
    for (uint32_t i = 0; i + 1 < n; i += 2) {
        add_tiles(cb_part, cb_part, i, i + 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
    cb_pop_front(cb_part, n);
}

template <
    uint32_t cb_chips, uint32_t cb_r, uint32_t cb_sq, uint32_t cb_s, uint32_t cb_scaler, uint32_t cb_g,
    uint32_t cb_rn>
ALWI void combine_chips_norm(uint32_t n_chips) {
    // r = sum of the chip partials, in chip order: ((c0 + c1) + (c2 + c3))
    cb_wait_front(cb_chips, n_chips);
    cb_reserve_back(cb_r, 1);
    reconfig_data_format(cb_chips, cb_chips);
    pack_reconfig_data_format(cb_r);
    add_init(cb_chips, cb_chips, true);
    tile_regs_acquire();
    for (uint32_t i = 0; i + 1 < n_chips; i += 2) {
        add_tiles(cb_chips, cb_chips, i, i + 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_r);
    tile_regs_release();
    cb_push_back(cb_r, 1);
    cb_pop_front(cb_chips, n_chips);

    // sq = r * r
    cb_wait_front(cb_r, 1);
    cb_reserve_back(cb_sq, 1);
    reconfig_data_format(cb_r, cb_r);
    pack_reconfig_data_format(cb_sq);
    mul_init(cb_r, cb_r);
    tile_regs_acquire();
    mul_tiles(cb_r, cb_r, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_sq);
    tile_regs_release();
    cb_push_back(cb_sq, 1);

    // s = rsqrt(sum(sq) / 768 + eps)   (element [0,0] of cb_s)
    cb_wait_front(cb_sq, 1);
    cb_wait_front(cb_scaler, 1);
    cb_reserve_back(cb_s, 1);
    reconfig_data_format(cb_sq, cb_scaler);
    pack_reconfig_data_format(cb_s);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(cb_sq, cb_scaler, cb_s);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(cb_sq, cb_scaler, 0, 0, 0);
    reduce_uninit();
    binop_with_scalar_tile_init();
    mul_unary_tile(0, F32_ONE_768TH);
    add_unary_tile(0, F32_EPS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_s);
    tile_regs_release();
    cb_push_back(cb_s, 1);
    cb_pop_front(cb_sq, 1);

    // rn = (r * s) * g -> bf16
    cb_wait_front(cb_s, 1);
    cb_wait_front(cb_g, 1);
    cb_reserve_back(cb_rn, 1);
    reconfig_data_format(cb_r, cb_s);
    pack_reconfig_data_format(cb_rn);
    mul_bcast_scalar_init(cb_r, cb_s);
    tile_regs_acquire();
    mul_tiles_bcast_scalar(cb_r, cb_s, 0, 0, 0);
    reconfig_data_format_srcb(cb_g);
    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_g);
    mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_g, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rn);
    tile_regs_release();
    cb_push_back(cb_rn, 1);
    cb_pop_front(cb_s, 1);
    cb_pop_front(cb_r, 1);
}

}  // namespace nemo_moe
#endif  // TRISC
