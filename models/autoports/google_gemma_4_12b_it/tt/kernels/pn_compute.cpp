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
#include "api/compute/eltwise_unary/eltwise_unary.h"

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

// squares of cb_in's CW tiles (fp32) -> cb_sq; row sums of squares (matmul with a ones tile: every column holds the
// row's sum) -> cb_psum
FORCE_INLINE void partial_sumsq(uint32_t cb_in) {
    cb_wait_front(cb_in, CW);
    reconfig_data_format_srca(cb_in);
    pack_reconfig_data_format(cb_sq);
    copy_init(cb_in);
    square_tile_init();
    for (uint32_t i = 0; i < CW; ++i) {
        tile_regs_acquire();
        copy_tile(cb_in, i, 0);
        square_tile(0);
        tile_regs_commit();
        cb_reserve_back(cb_sq, 1);
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
        cb_push_back(cb_sq, 1);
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

// rinv = rsqrt(sum of the NG partials / H + eps) -> cb_rinv
FORCE_INLINE void rinv_from_parts() {
    cb_wait_front(cb_parts, NG);
    reconfig_data_format_srca(cb_parts);
    pack_reconfig_data_format(cb_rinv);
    tile_regs_acquire();
    copy_init(cb_parts);
    copy_tile(cb_parts, 0, 0);
    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_parts);
    for (uint32_t w = 1; w < NG; ++w) {
        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_parts, w, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_H_BITS);
    add_unary_tile(0, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_reserve_back(cb_rinv, 1);
    tile_regs_wait();
    pack_tile(0, cb_rinv);
    tile_regs_release();
    cb_push_back(cb_rinv, 1);
    cb_pop_front(cb_parts, NG);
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
        partial_sumsq(cb_a);
        rinv_from_parts();
        cb_wait_front(cb_rinv, 1);
        cb_wait_front(cb_x, CW);
        // y = x + a * rinv * g  (MODE 1: * s)
        for (uint32_t i = 0; i < CW; ++i) {
            tile_regs_acquire();
            reconfig_data_format(cb_a, cb_rinv);
            mul_init(cb_a, cb_rinv);
            mul_tiles(cb_a, cb_rinv, i, 0, 0);
            reconfig_data_format_srcb(cb_g);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_g);
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_g, i, 0);
            reconfig_data_format_srcb(cb_x);
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x);
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x, i, 0);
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
        cb_pop_front(cb_rinv, 1);
        cb_pop_front(cb_a, CW);
        cb_pop_front(cb_x, CW);
        if constexpr (MODE == 0) {
            // h = x2 * rinv(x2), on the bf16 x2 that is also the residual output
            partial_sumsq(cb_x2c);
            rinv_from_parts();
            cb_wait_front(cb_rinv, 1);
            reconfig_data_format(cb_x2c, cb_rinv);
            pack_reconfig_data_format(cb_h);
            mul_init(cb_x2c, cb_rinv);
            for (uint32_t i = 0; i < CW; ++i) {
                tile_regs_acquire();
                mul_tiles(cb_x2c, cb_rinv, i, 0, 0);
                tile_regs_commit();
                cb_reserve_back(cb_h, 1);
                tile_regs_wait();
                pack_tile(0, cb_h);
                tile_regs_release();
                cb_push_back(cb_h, 1);
            }
            cb_pop_front(cb_rinv, 1);
            cb_pop_front(cb_x2c, CW);
        }
    }
}
