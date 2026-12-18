// SPDX-License-Identifier: Apache-2.0
// Prefill q/k/v head post-processing (PQ) compute (TRISC). One item = one 32-row tile of one head (DHt tiles):
//   q, k: out = rope(rms(x) * w)     (rope: out_d = xn_d * cos_d -/+ xn_{d +/- DHt/2} * sin_d, rotate-half pairs)
//   v:    out = rms(x)
// rms over the head dim (all on this core). Items of a core are consecutive (row-major over (row, slot)); cos/sin of a
// row are pushed by the reader when a row starts and popped here when it ends.
// Compile-time args: cb_x, cb_ones, cb_sq, cb_rinv, cb_xn, cb_wq, cb_wk, cb_cos, cb_sin, cb_out,
//                    DHt, NQ, NKV, INV_D_BITS, EPS_BITS
// Runtime args: item0, n_items
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_ones = get_compile_time_arg_val(1);
constexpr uint32_t cb_sq = get_compile_time_arg_val(2);
constexpr uint32_t cb_rinv = get_compile_time_arg_val(3);
constexpr uint32_t cb_xn = get_compile_time_arg_val(4);
constexpr uint32_t cb_wq = get_compile_time_arg_val(5);
constexpr uint32_t cb_wk = get_compile_time_arg_val(6);
constexpr uint32_t cb_cos = get_compile_time_arg_val(7);
constexpr uint32_t cb_sin = get_compile_time_arg_val(8);
constexpr uint32_t cb_out = get_compile_time_arg_val(9);
constexpr uint32_t DHt = get_compile_time_arg_val(10);
constexpr uint32_t NQ = get_compile_time_arg_val(11);
constexpr uint32_t NKV = get_compile_time_arg_val(12);
constexpr uint32_t INV_D_BITS = get_compile_time_arg_val(13);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(14);
constexpr uint32_t NSLOT = NQ + 2 * NKV;
constexpr uint32_t HALF = DHt / 2;

// rinv = rsqrt(mean(x^2) + eps) of cb_x's DHt tiles (row value in every column) -> cb_rinv (fp32)
FORCE_INLINE void rinv_of_x() {
    reconfig_data_format(cb_x, cb_x);
    pack_reconfig_data_format(cb_sq);
    mul_init(cb_x, cb_x);
    for (uint32_t d0 = 0; d0 < DHt; d0 += 4) {
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; ++d) {
            mul_tiles(cb_x, cb_x, d0 + d, d0 + d, d);
        }
        tile_regs_commit();
        cb_reserve_back(cb_sq, 4);
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; ++d) {
            pack_tile(d, cb_sq);
        }
        tile_regs_release();
        cb_push_back(cb_sq, 4);
    }
    reconfig_data_format<SrcOrder::Reverse>(cb_sq, cb_ones);
    pack_reconfig_data_format(cb_rinv);
    matmul_init(cb_sq, cb_ones);
    cb_wait_front(cb_sq, DHt);
    tile_regs_acquire();
    for (uint32_t d = 0; d < DHt; ++d) {
        matmul_tiles(cb_sq, cb_ones, d, 0, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_D_BITS);
    add_unary_tile(0, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    cb_reserve_back(cb_rinv, 1);
    tile_regs_wait();
    pack_tile(0, cb_rinv);
    tile_regs_release();
    cb_push_back(cb_rinv, 1);
    cb_pop_front(cb_sq, DHt);
}

void kernel_main() {
    const uint32_t item0 = get_arg_val<uint32_t>(0);
    const uint32_t n_items = get_arg_val<uint32_t>(1);
    if (n_items == 0) {
        return;
    }
    compute_kernel_hw_startup(cb_x, cb_x, cb_out);
    cb_wait_front(cb_ones, 1);
    cb_wait_front(cb_wq, DHt);
    cb_wait_front(cb_wk, DHt);
    bool seg_rope = false;
    for (uint32_t it = item0; it < item0 + n_items; ++it) {
        const uint32_t slot = it % NSLOT;
        const bool is_v = slot >= NQ + NKV;
        const uint32_t cb_w = slot < NQ ? cb_wq : cb_wk;
        const bool row_start = it == item0 || slot == 0;
        const bool row_end = it + 1 == item0 + n_items || slot == NSLOT - 1;
        if (row_start) {
            // the reader pushes a row's cos/sin iff this core has a q/k item of the row (slots: q, k, then v)
            seg_rope = slot < NQ + NKV;
        }
        cb_wait_front(cb_x, DHt);
        rinv_of_x();
        cb_wait_front(cb_rinv, 1);
        // xn = x * rinv (* w): FPU (rinv through srcB keeps 19 bits; x and w are exact bf16)
        const uint32_t cb_n = is_v ? cb_out : cb_xn;
        reconfig_data_format(cb_x, cb_rinv);
        pack_reconfig_data_format(cb_n);
        for (uint32_t d = 0; d < DHt; ++d) {
            tile_regs_acquire();
            mul_init(cb_x, cb_rinv);
            mul_tiles(cb_x, cb_rinv, d, 0, 0);
            if (!is_v) {
                reconfig_data_format_srcb(cb_w);
                mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_w);
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_w, d, 0);
                reconfig_data_format_srcb(cb_rinv);
            }
            tile_regs_commit();
            cb_reserve_back(cb_n, 1);
            tile_regs_wait();
            pack_tile(0, cb_n);
            tile_regs_release();
            cb_push_back(cb_n, 1);
        }
        cb_pop_front(cb_rinv, 1);
        cb_pop_front(cb_x, DHt);
        if (!is_v) {
            cb_wait_front(cb_cos, DHt);
            cb_wait_front(cb_sin, DHt);
            cb_wait_front(cb_xn, DHt);
            reconfig_data_format(cb_xn, cb_cos);
            pack_reconfig_data_format(cb_out);
            for (uint32_t d = 0; d < DHt; ++d) {
                const uint32_t pd = d < HALF ? d + HALF : d - HALF;
                tile_regs_acquire();
                mul_init(cb_xn, cb_cos);
                mul_tiles(cb_xn, cb_cos, d, d, 0);
                mul_tiles(cb_xn, cb_sin, pd, d, 1);
                if (d < HALF) {
                    sub_binary_tile_init();
                    sub_binary_tile(0, 1, 0);
                } else {
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                }
                tile_regs_commit();
                cb_reserve_back(cb_out, 1);
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
                cb_push_back(cb_out, 1);
            }
            cb_pop_front(cb_xn, DHt);
        }
        if (row_end && seg_rope) {
            cb_pop_front(cb_cos, DHt);
            cb_pop_front(cb_sin, DHt);
        }
    }
}
