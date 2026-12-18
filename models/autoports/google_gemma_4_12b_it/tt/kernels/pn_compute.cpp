// SPDX-License-Identifier: Apache-2.0
// Prefill norm + residual block (PN) compute (TRISC). One core owns CW hidden column tiles of its row tiles; the
// row's sum of squares is the sum of the partials of the NG cores of its row group (exchanged by the writer).
//   MODE 0 (post-attention): x2 = x + a * rinv(a) * g        -> cb_x2w (bf16, written) and cb_x2c (kept)
//                            h  = x2 * rinv(x2)               -> cb_h   (bf16, written)
//   MODE 1 (post-feedforward): out = (x + a * rinv(a) * g) * s -> cb_x2w (bf16, written)
// Compile-time args: cb_a, cb_x, cb_g, cb_ones, cb_sq, cb_psum, cb_parts, cb_rinv, cb_x2w, cb_x2c, cb_h,
//                    CW, NG, MODE, INV_H_BITS, EPS_BITS, S_BITS
// Runtime args: n_rows (row tiles of this core; 0: idle)
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t cb_a = get_compile_time_arg_val(0);
constexpr uint32_t cb_x = get_compile_time_arg_val(1);
constexpr uint32_t cb_g = get_compile_time_arg_val(2);
constexpr uint32_t cb_ones = get_compile_time_arg_val(3);
constexpr uint32_t cb_sq = get_compile_time_arg_val(4);
constexpr uint32_t cb_psum = get_compile_time_arg_val(5);
constexpr uint32_t cb_parts = get_compile_time_arg_val(6);
constexpr uint32_t cb_rinv = get_compile_time_arg_val(7);
constexpr uint32_t cb_x2w = get_compile_time_arg_val(8);
constexpr uint32_t cb_x2c = get_compile_time_arg_val(9);
constexpr uint32_t cb_h = get_compile_time_arg_val(10);
constexpr uint32_t CW = get_compile_time_arg_val(11);
constexpr uint32_t NG = get_compile_time_arg_val(12);
constexpr uint32_t MODE = get_compile_time_arg_val(13);
constexpr uint32_t INV_H_BITS = get_compile_time_arg_val(14);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(15);
constexpr uint32_t S_BITS = get_compile_time_arg_val(16);

// squares of cb_in's CW tiles -> cb_sq (FPU, bf16 x bf16 is exact in fp32 dest; 4 tiles per dest acquire); row sums
// of squares (matmul with a ones tile: every column holds the row's sum) -> cb_psum
FORCE_INLINE void partial_sumsq(uint32_t cb_in) {
    cb_wait_front(cb_in, CW);
    reconfig_data_format(cb_in, cb_in);
    pack_reconfig_data_format(cb_sq);
    mul_init(cb_in, cb_in);
    for (uint32_t i0 = 0; i0 < CW; i0 += 4) {
        const uint32_t n = (CW - i0) < 4 ? (CW - i0) : 4;
        tile_regs_acquire();
        for (uint32_t d = 0; d < n; ++d) {
            mul_tiles(cb_in, cb_in, i0 + d, i0 + d, d);
        }
        tile_regs_commit();
        cb_reserve_back(cb_sq, n);
        tile_regs_wait();
        for (uint32_t d = 0; d < n; ++d) {
            pack_tile(d, cb_sq);
        }
        tile_regs_release();
        cb_push_back(cb_sq, n);
    }
    reconfig_data_format<SrcOrder::Reverse>(cb_sq, cb_ones);
    pack_reconfig_data_format(cb_psum);
    matmul_init(cb_sq, cb_ones);
    cb_wait_front(cb_sq, CW);
    tile_regs_acquire();
    for (uint32_t i = 0; i < CW; ++i) {
        matmul_tiles(cb_sq, cb_ones, i, 0, 0);
    }
    tile_regs_commit();
    cb_reserve_back(cb_psum, 1);
    tile_regs_wait();
    pack_tile(0, cb_psum);
    tile_regs_release();
    cb_push_back(cb_psum, 1);
    cb_pop_front(cb_sq, CW);
}

// dst0 = rinv = rsqrt(sum of the NG partials / H + eps). cb_parts unpacks straight to dest: the sum stays fp32.
FORCE_INLINE void rinv_to_dst0() {
    reconfig_data_format_srca(cb_parts);
    copy_init(cb_parts);
    copy_tile(cb_parts, 0, 0);
    add_binary_tile_init();
    for (uint32_t w = 1; w < NG; ++w) {
        copy_tile(cb_parts, w, 1);
        add_binary_tile(0, 1, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_H_BITS);
    add_unary_tile(0, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
}

// rinv as two bf16 tiles in cb_rinv: hi = bf16(rinv), lo = bf16(rinv - hi) (16 significant bits). The normalize loops
// then copy only bf16 tiles (one unpacker setup) and compute a * rinv = a * hi + a * lo in fp32 on the SFPU.
FORCE_INLINE void rinv_from_parts() {
    cb_wait_front(cb_parts, NG);
    tile_regs_acquire();
    rinv_to_dst0();
    tile_regs_commit();
    cb_reserve_back(cb_rinv, 1);
    tile_regs_wait();
    pack_reconfig_data_format(cb_rinv);
    pack_tile(0, cb_rinv);
    tile_regs_release();
    cb_push_back(cb_rinv, 1);
    cb_wait_front(cb_rinv, 1);
    tile_regs_acquire();
    rinv_to_dst0();
    reconfig_data_format_srca(cb_rinv);
    copy_init(cb_rinv);
    copy_tile(cb_rinv, 0, 1);
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);
    tile_regs_commit();
    cb_reserve_back(cb_rinv, 1);
    tile_regs_wait();
    pack_tile(0, cb_rinv);
    tile_regs_release();
    cb_push_back(cb_rinv, 1);
    cb_pop_front(cb_parts, NG);
}

// dst0 = cb_in[i] * rinv (fp32; uses dst1, dst2). The caller set up the unpacker for bf16 copies.
FORCE_INLINE void scaled_to_dst0(uint32_t cb_in, uint32_t i) {
    copy_init(cb_in);
    copy_tile(cb_in, i, 0);
    copy_tile(cb_rinv, 0, 1);
    copy_tile(cb_rinv, 1, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 2);
    mul_binary_tile(0, 1, 0);
    add_binary_tile_init();
    add_binary_tile(0, 2, 0);
}

void kernel_main() {
    const uint32_t n_rows = get_arg_val<uint32_t>(0);
    if (n_rows == 0) {
        return;
    }
    compute_kernel_hw_startup(cb_a, cb_g, cb_x2w);
    cb_wait_front(cb_ones, 1);
    cb_wait_front(cb_g, CW);
    for (uint32_t r = 0; r < n_rows; ++r) {
        {
            DeviceZoneScopedN("PN-SQ1");
            partial_sumsq(cb_a);
        }
        {
            DeviceZoneScopedN("PN-RINV1");
            rinv_from_parts();
        }
        cb_wait_front(cb_rinv, 2);
        cb_wait_front(cb_x, CW);
        DeviceZoneScopedN("PN-NORM");
        reconfig_data_format_srca(cb_a);  // a, g, x, rinv: all bf16
        // y = x + a * rinv * g  (MODE 1: * s), fp32 on the SFPU
        for (uint32_t i = 0; i < CW; ++i) {
            tile_regs_acquire();
            scaled_to_dst0(cb_a, i);
            copy_init(cb_g);
            copy_tile(cb_g, i, 1);
            copy_tile(cb_x, i, 2);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            add_binary_tile_init();
            add_binary_tile(0, 2, 0);
            if constexpr (MODE == 1) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, S_BITS);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_x2w);
            cb_reserve_back(cb_x2w, 1);
            pack_tile(0, cb_x2w);
            cb_push_back(cb_x2w, 1);
            if constexpr (MODE == 0) {
                pack_reconfig_data_format(cb_x2c);
                cb_reserve_back(cb_x2c, 1);
                pack_tile(0, cb_x2c);
                cb_push_back(cb_x2c, 1);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_rinv, 2);
        cb_pop_front(cb_a, CW);
        cb_pop_front(cb_x, CW);
        if constexpr (MODE == 0) {
            // h = x2 * rinv(x2), on the bf16 x2 that is also the residual output
            partial_sumsq(cb_x2c);
            rinv_from_parts();
            cb_wait_front(cb_rinv, 2);
            reconfig_data_format_srca(cb_x2c);
            for (uint32_t i = 0; i < CW; ++i) {
                tile_regs_acquire();
                scaled_to_dst0(cb_x2c, i);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_h);
                cb_reserve_back(cb_h, 1);
                pack_tile(0, cb_h);
                tile_regs_release();
                cb_push_back(cb_h, 1);
            }
            cb_pop_front(cb_rinv, 2);
            cb_pop_front(cb_x2c, CW);
        }
    }
}
