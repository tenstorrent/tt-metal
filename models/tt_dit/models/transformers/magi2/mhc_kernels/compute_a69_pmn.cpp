// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a69 "pmn": pre mix + pre-norm of one row-tile per work unit, the arithmetic of the three ops it replaces:
//   phase 1 (compute_mhc_mix.cpp MHC_MODE 4): per column tile the 4 stream tiles and the compact coefficient tile in
//            dest, magi_pre_v3_mix, fp32 -> bf16 typecast; packed to the resident CB_XL (bf16, Ct tiles) instead of
//            DRAM;
//   phase 2 (compute_sumsq.cpp): acc = x_0^2 (SFPU multiply), acc + x_k * x_k (addcmul) for k = 1 .. Ct-1 from CB_XL,
//            the 32-lane fold; then (compute_norm_apply.cpp NA_SS) rs = rsqrt(acc * INV + EPS) -> CB_RS (fp32);
//   phase 3 (compute_norm_apply.cpp): out = round((x * rs) * w), rs broadcast from column 0 (exact fp32
//            unpack-to-dest column broadcast), w the weight row (row broadcast) or the whole tile for mixed rows.
// Dest: fp32, full sync (8 slots).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/copy_dest_rows.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "magi_pre_v3_sfpu.hpp"

namespace {

constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_COL = get_compile_time_arg_val(1);
constexpr uint32_t CB_XL = get_compile_time_arg_val(2);
constexpr uint32_t CB_RS = get_compile_time_arg_val(3);
constexpr uint32_t CB_W = get_compile_time_arg_val(4);
constexpr uint32_t CB_FLAG = get_compile_time_arg_val(5);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(6);
constexpr uint32_t CT = get_compile_time_arg_val(7);
constexpr uint32_t INV_BITS = get_compile_time_arg_val(8);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(9);
constexpr uint32_t XB = get_compile_time_arg_val(10);
constexpr uint32_t N = 4;
constexpr uint32_t PMN_F32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t PMN_BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
constexpr uint32_t ONE = 0x3F800000u;
constexpr uint32_t D_ACC = 0, D_X = 1, D_T = 2;

FORCE_INLINE void add_scratch() {
    add_binary_tile_init();
    add_binary_tile(D_ACC, D_T, D_ACC);
}

FORCE_INLINE uint32_t read_flag() {
    uint32_t value = 0;
    UNPACK({
        uint32_t operand_id = get_operand_id(CB_FLAG);
        uint32_t byte_address = get_local_cb_interface(operand_id).fifo_rd_ptr << 4;
        value = reinterpret_cast<volatile uint32_t*>(byte_address)[0];
        mailbox_write(ckernel::ThreadId::MathThreadId, value);
        mailbox_write(ckernel::ThreadId::PackThreadId, value);
    })
    MATH(value = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(value = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    return value;
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_OUT);
#ifndef MHC_CORE_OFF
#define MHC_CORE_OFF 0
#endif
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y() - MHC_CORE_OFF;
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t num_units = BASE + (core_i < REM ? 1 : 0);

    CircularBuffer cbx(CB_X), cbcol(CB_COL), cbxl(CB_XL), cbrs(CB_RS), cbw(CB_W), cbf(CB_FLAG), cbo(CB_OUT);

    for (uint32_t u = 0; u < num_units; ++u) {
        // phase 1: pre mix -> CB_XL
        cbcol.wait_front(1);
        reconfig_data_format_srca(CB_X);
        pack_reconfig_data_format(CB_XL);
        cbxl.reserve_back(CT);
        for (uint32_t c0 = 0; c0 < CT; c0 += XB) {
            cbx.wait_front(N * XB);
            for (uint32_t b = 0; b < XB; ++b) {
                tile_regs_acquire();
                copy_init(CB_X);
                for (uint32_t i = 0; i < N; ++i) {
                    copy_tile(CB_X, b * N + i, i);
                }
                copy_tile(CB_COL, 0, N);
                MATH((SFPU_UNARY_INIT(unused)));
                MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, magi_pre_v3_mix, 0,
                                                       VectorMode::RC_custom)));
                typecast_tile_init<PMN_F32, PMN_BF16>();
                typecast_tile<PMN_F32, PMN_BF16>(D_ACC);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(D_ACC, CB_XL, c0 + b);
                tile_regs_release();
            }
            cbx.pop_front(N * XB);
        }
        cbxl.push_back(CT);
        cbcol.pop_front(1);

        // phase 2: row sums of squares (compute_sumsq.cpp), rs (compute_norm_apply.cpp NA_SS)
        cbxl.wait_front(CT);
        reconfig_data_format_srca(CB_XL);
        tile_regs_acquire();
        for (uint32_t k = 0; k < CT; ++k) {
            copy_init(CB_XL);
            copy_tile(CB_XL, k, D_X);
            if (k == 0) {
                mul_binary_tile_init();
                mul_binary_tile(D_X, D_X, D_ACC);
            } else {
                addcmul_tile_init();
                addcmul_tile<DataFormat::Float32>(D_ACC, D_X, D_X, D_ACC, ONE);
            }
        }
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(D_ACC);
        copy_dest_values_init();
        for (uint32_t band = 0; band < 4; ++band) {
            copy_dest_rows(D_T, band, D_ACC, band + 4);  // rows 16-31 -> 0-15
        }
        add_scratch();
        copy_dest_values_init();
        copy_dest_rows(D_T, 0, D_ACC, 2);  // rows 8-15 -> 0-7
        copy_dest_rows(D_T, 1, D_ACC, 3);
        add_scratch();
        copy_dest_values_init();
        copy_dest_rows(D_T, 0, D_ACC, 1);  // rows 4-7 -> 0-3
        add_scratch();
        copy_dest_values_init();
        copy_dest_row(D_T, 0, D_ACC, 2);  // rows 2-3 -> 0-1
        copy_dest_row(D_T, 1, D_ACC, 3);
        add_scratch();
        copy_dest_values_init();
        copy_dest_row(D_T, 0, D_ACC, 1);  // row 1 -> 0
        add_scratch();
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(D_ACC);
        binop_with_scalar_tile_init();
        mul_unary_tile(D_ACC, INV_BITS);
        add_unary_tile(D_ACC, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile<RsqrtMode::Default>(D_ACC);
        tile_regs_commit();
        tile_regs_wait();
        cbrs.reserve_back(1);
        pack_reconfig_data_format(CB_RS);
        pack_tile(D_ACC, CB_RS);
        cbrs.push_back(1);
        tile_regs_release();

        // phase 3: apply
        cbrs.wait_front(1);
        cbf.wait_front(1);
        const uint32_t mixed = read_flag();
        pack_reconfig_data_format(CB_OUT);
        for (uint32_t c = 0; c < CT; ++c) {
            cbw.wait_front(1);
            tile_regs_acquire();
            reconfig_data_format_srca(CB_XL);
            copy_init(CB_XL);
            copy_tile(CB_XL, c, D_ACC);
            reconfig_data_format_srca(CB_RS);
            unary_bcast_init<BroadcastType::COL>(CB_RS);
            unary_bcast<BroadcastType::COL>(CB_RS, 0, D_X);
            unary_bcast_uninit<BroadcastType::COL>(CB_RS);
            mul_binary_tile_init();
            mul_binary_tile(D_ACC, D_X, D_ACC);
            if (mixed) {
                copy_init(CB_W);
                copy_tile(CB_W, 0, D_X);
            } else {
                unary_bcast_init<BroadcastType::ROW>(CB_W);
                unary_bcast<BroadcastType::ROW>(CB_W, 0, D_X);
                unary_bcast_uninit<BroadcastType::ROW>(CB_W);
            }
            mul_binary_tile_init();
            mul_binary_tile(D_ACC, D_X, D_ACC);
            typecast_tile_init<PMN_F32, PMN_BF16>();
            typecast_tile<PMN_F32, PMN_BF16>(D_ACC);
            tile_regs_commit();
            cbw.pop_front(1);
            tile_regs_wait();
            cbo.reserve_back(1);
            pack_tile(D_ACC, CB_OUT);
            cbo.push_back(1);
            tile_regs_release();
        }
        cbf.pop_front(1);
        cbrs.pop_front(1);
        cbxl.pop_front(CT);
    }
}
