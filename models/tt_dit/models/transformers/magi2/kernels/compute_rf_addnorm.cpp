// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 refiner residual add + RMS norm over TP (rf_kernels.add_norm), worker cores. Per row-tile of this core:
//   add:  h = x + d and the row's sum of squares of h, compute_rf_addss.cpp's arithmetic (h to CB_HOUT for DRAM and
//         to CB_KEEP, kept for the norm; the ss tile to CB_SS, the writer sends it to the TP peers);
//   norm: the TP devices' P partial sums (CB_RB, broadcast tiles in device order) summed in that order, then
//         compute_norm_apply.cpp's arithmetic on the kept h (one-modality weight, row-broadcast): out bf16.
// The norm of row-tile j runs after the add of row-tile j + LOOK (the peers' sums arrive meanwhile).
// Dest (fp32, half sync: 4 tiles): 0 = acc, 1 = x / h / operand, 2 = d / fold scratch.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "fold_lanes.hpp"
#include "work_split.hpp"

namespace {

constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_D = get_compile_time_arg_val(1);
constexpr uint32_t CB_ACC = get_compile_time_arg_val(2);
constexpr uint32_t CB_HOUT = get_compile_time_arg_val(3);
constexpr uint32_t CB_SS = get_compile_time_arg_val(4);
constexpr uint32_t CB_KEEP = get_compile_time_arg_val(5);
constexpr uint32_t CB_RB = get_compile_time_arg_val(6);
constexpr uint32_t CB_RS = get_compile_time_arg_val(7);
constexpr uint32_t CB_W = get_compile_time_arg_val(8);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(9);
constexpr uint32_t WT = get_compile_time_arg_val(10);
constexpr uint32_t BLOCK = get_compile_time_arg_val(11);
constexpr uint32_t P = get_compile_time_arg_val(12);
constexpr uint32_t LOOK = get_compile_time_arg_val(13);
constexpr uint32_t INV_BITS = get_compile_time_arg_val(14);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(15);
constexpr uint32_t ONE = 0x3F800000u;
constexpr uint32_t D_ACC = 0, D_X = 1, D_T = 2;

FORCE_INLINE void add_row(CircularBuffer& cbx, CircularBuffer& cbd, CircularBuffer& cba, CircularBuffer& cbh,
                          CircularBuffer& cbk, CircularBuffer& cbs) {
    pack_reconfig_data_format(CB_HOUT);
    for (uint32_t k = 0; k < WT; k += BLOCK) {
        cbx.wait_front(BLOCK);
        cbd.wait_front(BLOCK);
        for (uint32_t b = 0; b < BLOCK; ++b) {
            const bool first = (k + b) == 0;
            if (!first) {
                cba.wait_front(1);
            }
            tile_regs_acquire();
            reconfig_data_format_srca(CB_X);
            copy_init(CB_X);
            copy_tile(CB_X, b, D_X);
            reconfig_data_format_srca(CB_D);
            copy_init(CB_D);
            copy_tile(CB_D, b, D_T);
            add_binary_tile_init();
            add_binary_tile(D_X, D_T, D_X);
            if (first) {
                mul_binary_tile_init();
                mul_binary_tile(D_X, D_X, D_ACC);
            } else {
                reconfig_data_format_srca(CB_ACC);
                copy_init(CB_ACC);
                copy_tile(CB_ACC, 0, D_ACC);
                addcmul_tile_init();
                addcmul_tile<DataFormat::Float32>(D_ACC, D_X, D_X, D_ACC, ONE);
            }
            tile_regs_commit();
            if (!first) {
                cba.pop_front(1);
            }
            tile_regs_wait();
            cbh.reserve_back(1);
            pack_tile(D_X, CB_HOUT);
            cbh.push_back(1);
            cbk.reserve_back(1);
            pack_tile(D_X, CB_KEEP);
            cbk.push_back(1);
            cba.reserve_back(1);
            pack_tile(D_ACC, CB_ACC);
            cba.push_back(1);
            tile_regs_release();
        }
        cbx.pop_front(BLOCK);
        cbd.pop_front(BLOCK);
    }
    cba.wait_front(1);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_ACC);
    copy_init(CB_ACC);
    copy_tile(CB_ACC, 0, D_ACC);
    fold_lanes<D_ACC, D_T>();
    tile_regs_commit();
    cba.pop_front(1);
    tile_regs_wait();
    cbs.reserve_back(1);
    pack_tile(D_ACC, CB_SS);
    cbs.push_back(1);
    tile_regs_release();
}

FORCE_INLINE void norm_row(CircularBuffer& cbrb, CircularBuffer& cbrs, CircularBuffer& cbk, CircularBuffer& cbo) {
    // rs = rsqrt(sum_p ss_p * INV + EPS), the parts summed in device order (compute_norm_apply.cpp)
    cbrb.wait_front(P);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_RB);
    copy_init(CB_RB);
    copy_tile(CB_RB, 0, D_ACC);
    for (uint32_t t = 1; t < P; ++t) {
        copy_init(CB_RB);
        copy_tile(CB_RB, t, D_X);
        add_binary_tile_init();
        add_binary_tile(D_ACC, D_X, D_ACC);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(D_ACC, INV_BITS);
    add_unary_tile(D_ACC, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile<RsqrtMode::Default>(D_ACC);
    tile_regs_commit();
    cbrb.pop_front(P);
    tile_regs_wait();
    cbrs.reserve_back(1);
    pack_reconfig_data_format(CB_RS);
    pack_tile(D_ACC, CB_RS);
    cbrs.push_back(1);
    tile_regs_release();
    cbrs.wait_front(1);

    pack_reconfig_data_format(CB_OUT);
    for (uint32_t c = 0; c < WT; ++c) {
        cbk.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_KEEP);
        copy_init(CB_KEEP);
        copy_tile(CB_KEEP, 0, D_ACC);
        reconfig_data_format_srca(CB_RS);
        copy_init(CB_RS);
        copy_tile(CB_RS, 0, D_X);
        mul_binary_tile_init();
        mul_binary_tile(D_ACC, D_X, D_ACC);
        unary_bcast_init<BroadcastType::ROW>(CB_W);
        unary_bcast<BroadcastType::ROW>(CB_W, c, D_X);
        unary_bcast_uninit<BroadcastType::ROW>(CB_W);
        mul_binary_tile_init();
        mul_binary_tile(D_ACC, D_X, D_ACC);
        constexpr uint32_t f32 = static_cast<uint32_t>(DataFormat::Float32);
        constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);
        typecast_tile_init<f32, bf16>();
        typecast_tile<f32, bf16>(D_ACC);
        tile_regs_commit();
        cbk.pop_front(1);
        tile_regs_wait();
        cbo.reserve_back(1);
        pack_tile(D_ACC, CB_OUT);
        cbo.push_back(1);
        tile_regs_release();
    }
    cbrs.pop_front(1);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_HOUT);
    const uint32_t count = core_work().count;

    CircularBuffer cbx(CB_X), cbd(CB_D), cba(CB_ACC), cbh(CB_HOUT), cbs(CB_SS), cbk(CB_KEEP);
    CircularBuffer cbrb(CB_RB), cbrs(CB_RS), cbw(CB_W), cbo(CB_OUT);
    if (count > 0) {
        cbw.wait_front(WT);  // the weight's row 0 per column tile, for the whole launch
    }
    for (uint32_t j = 0; j < count + LOOK; ++j) {
        if (j < count) {
            add_row(cbx, cbd, cba, cbh, cbk, cbs);
        }
        if (j >= LOOK) {
            norm_row(cbrb, cbrs, cbk, cbo);
        }
    }
    if (count > 0) {
        cbw.pop_front(WT);
    }
}
