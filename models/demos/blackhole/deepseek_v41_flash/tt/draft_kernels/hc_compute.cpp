// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Verify head collapse (DSV41_HEAD_COLLFUSE), compute. Per column tile j: the hc_pre collapse y_t = pre_t @ streams_t,j for every token t
// (matmul_tiles of the stock tiles, HiFi4 / fp32 DST as the stock matmul: one K tile, nothing accumulated across tiles), packed to cb_y; the
// writer gathers row 0 of the T tiles into one tile (the stock reshape [T,1,1,D] -> [1,1,T,D]); then the colltail steps of ct_compute2.cpp:
// x = fp32(bf16(y)) through an L1 bf16 tile and SrcA, x * x.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_pre = get_compile_time_arg_val(0);
    constexpr uint32_t cb_st = get_compile_time_arg_val(1);
    constexpr uint32_t cb_y = get_compile_time_arg_val(2);
    constexpr uint32_t cb_in = get_compile_time_arg_val(3);
    constexpr uint32_t cb_x = get_compile_time_arg_val(4);
    constexpr uint32_t cb_xx = get_compile_time_arg_val(5);
    constexpr uint32_t cb_mid = get_compile_time_arg_val(6);
    constexpr uint32_t T = get_compile_time_arg_val(7);
    constexpr uint32_t DF_IN = get_compile_time_arg_val(8);
    constexpr uint32_t DF_OUT = get_compile_time_arg_val(9);
    const uint32_t nt = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_pre, cb_st, cb_y);  // matmul: in0 -> SrcB, in1 -> SrcA
    CircularBuffer pre(cb_pre), st(cb_st), y(cb_y), in(cb_in), x(cb_x), xx(cb_xx), mid(cb_mid);
    pre.wait_front(T);
    for (uint32_t k = 0; k < nt; ++k) {
        reconfig_data_format(cb_st, cb_pre);  // (srca, srcb) = (in1, in0)
        pack_reconfig_data_format(cb_y);
        matmul_init(cb_pre, cb_st);
        st.wait_front(T);
        for (uint32_t t = 0; t < T; ++t) {
            y.reserve_back(1);
            tile_regs_acquire();
            matmul_tiles(cb_pre, cb_st, t, t, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_y);
            tile_regs_release();
            y.push_back(1);
        }
        st.pop_front(T);

        in.wait_front(1);
        mid.reserve_back(1);
        reconfig_data_format_srca(cb_in);
        pack_reconfig_data_format(cb_mid);
        tile_regs_acquire();
        copy_init(cb_in);
        copy_tile(cb_in, 0, 0);
        typecast_tile_init<DF_IN, DF_OUT>();
        typecast_tile<DF_IN, DF_OUT>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_mid);
        tile_regs_release();
        mid.push_back(1);
        in.pop_front(1);

        mid.wait_front(1);
        x.reserve_back(1);
        xx.reserve_back(1);
        reconfig_data_format_srca(cb_mid);
        pack_reconfig_data_format(cb_x);
        tile_regs_acquire();
        copy_init(cb_mid);
        copy_tile(cb_mid, 0, 0);
        copy_tile(cb_mid, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_x);
        pack_tile(1, cb_xx);
        tile_regs_release();
        x.push_back(1);
        xx.push_back(1);
        mid.pop_front(1);
    }
}
