// SPDX-License-Identifier: Apache-2.0
// LM head worker compute: rinv = rsqrt(mean(x^2) + eps) of the final hidden rows (every worker holds all of x),
// then per owned vocab column tile: logits = (x @ W'[:, tile]) * rinv (final-norm gamma folded into W'),
// softcapped: 30 * tanh(logits / 30), packed fp32; and each tile's per-row max (FPU reduce, bf16 precision) into
// cb_mx for the writer's top-64 filter.
// Compile-time args: cb_x, cb_w, cb_sq, cb_ones, cb_rinv, cb_lg, BT, KTX, INV_H_BITS, EPS_BITS, INV_CAP_BITS, CAP_BITS,
//                    cb_part, cb_lgi (compute-internal copy of the logits tile), cb_mx
// Runtime args: NT (column tiles)
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reduce.h"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_w = get_compile_time_arg_val(1);
constexpr uint32_t cb_sq = get_compile_time_arg_val(2);
constexpr uint32_t cb_ones = get_compile_time_arg_val(3);
constexpr uint32_t cb_rinv = get_compile_time_arg_val(4);
constexpr uint32_t cb_lg = get_compile_time_arg_val(5);
constexpr uint32_t BT = get_compile_time_arg_val(6);
constexpr uint32_t KTX = get_compile_time_arg_val(7);
constexpr uint32_t INV_H_BITS = get_compile_time_arg_val(8);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(9);
constexpr uint32_t INV_CAP_BITS = get_compile_time_arg_val(10);
constexpr uint32_t CAP_BITS = get_compile_time_arg_val(11);
constexpr uint32_t cb_part = get_compile_time_arg_val(12);
constexpr uint32_t cb_lgi = get_compile_time_arg_val(13);
constexpr uint32_t cb_mx = get_compile_time_arg_val(14);

void kernel_main() {
    const uint32_t NT = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_lg);
    cb_wait_front(cb_x, KTX);

    // sum of squares over the hidden dim: per chunk of 8 tiles, squares -> cb_sq, ones-matmul -> one partial
    // (cb_part); then the partials are added and turned into rinv
    constexpr uint32_t CH = 8, NCH = KTX / CH;
    static_assert(KTX % CH == 0);
    cb_wait_front(cb_ones, 1);
    for (uint32_t c = 0; c < NCH; ++c) {
        reconfig_data_format_srca(cb_x);
        pack_reconfig_data_format(cb_sq);
        copy_init(cb_x);
        square_tile_init();
        for (uint32_t k = c * CH; k < (c + 1) * CH; ++k) {
            tile_regs_acquire();
            copy_tile(cb_x, k, 0);
            square_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_sq, 1);
            pack_tile(0, cb_sq);
            cb_push_back(cb_sq, 1);
            tile_regs_release();
        }
        cb_wait_front(cb_sq, CH);
        reconfig_data_format<SrcOrder::Reverse>(cb_sq, cb_ones);
        pack_reconfig_data_format(cb_part);
        matmul_init(cb_sq, cb_ones);
        tile_regs_acquire();
        for (uint32_t k = 0; k < CH; ++k) {
            matmul_tiles(cb_sq, cb_ones, k, 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_part, 1);
        pack_tile(0, cb_part);
        cb_push_back(cb_part, 1);
        tile_regs_release();
        cb_pop_front(cb_sq, CH);
    }
    cb_wait_front(cb_part, NCH);
    reconfig_data_format_srca(cb_part);
    pack_reconfig_data_format(cb_rinv);
    tile_regs_acquire();
    copy_init(cb_part);
    copy_tile(cb_part, 0, 0);
    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_part);
    for (uint32_t c = 1; c < NCH; ++c) {
        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_part, c, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_H_BITS);
    add_unary_tile(0, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_rinv, 1);
    pack_tile(0, cb_rinv);
    cb_push_back(cb_rinv, 1);
    tile_regs_release();
    cb_pop_front(cb_part, NCH);
    cb_wait_front(cb_rinv, 1);

    // logits
    uint32_t ri = 0;
    bool have = false;
    pack_reconfig_data_format(cb_lg);
    for (uint32_t n = 0; n < NT; ++n) {
        reconfig_data_format<SrcOrder::Reverse>(cb_x, cb_w);
        matmul_init(cb_x, cb_w);
        tile_regs_acquire();
        for (uint32_t k = 0; k < KTX; ++k) {
            if (!have || ri == BT) {
                if (have) {
                    cb_pop_front(cb_w, BT);
                }
                cb_wait_front(cb_w, BT);
                ri = 0;
                have = true;
            }
            matmul_tiles(cb_x, cb_w, k, ri++, 0);
        }
        reconfig_data_format_srcb(cb_rinv);
        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_rinv);
        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_rinv, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_CAP_BITS);
        tanh_tile_init();
        tanh_tile(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, CAP_BITS);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_lg, 1);
        cb_reserve_back(cb_lgi, 1);
        pack_tile(0, cb_lg);
        pack_tile(0, cb_lgi);
        cb_push_back(cb_lg, 1);
        cb_push_back(cb_lgi, 1);
        tile_regs_release();
        // per-row max (column 0 of the output tile) for the writer: it then reads one value per user per tile and
        // scans a row's 32 logits only when they can enter that user's top-64
        cb_wait_front(cb_lgi, 1);
        reconfig_data_format(cb_lgi, cb_ones);  // srcA fp32 logits, srcB bf16 ones (reduce_init does not)
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_lgi, cb_ones, cb_mx);
        tile_regs_acquire();
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_lgi, cb_ones, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_mx, 1);
        pack_tile(0, cb_mx);
        cb_push_back(cb_mx, 1);
        tile_regs_release();
        reduce_uninit();
        cb_pop_front(cb_lgi, 1);
    }
    if (have) {
        cb_pop_front(cb_w, BT);
    }
    cb_pop_front(cb_x, KTX);
    cb_pop_front(cb_rinv, 1);
}
