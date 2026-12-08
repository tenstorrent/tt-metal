// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Verify head collapse tail (DSV41_HEAD_COLLTAIL), compute: x = fp32(bf16(y)), x * x. The bf16 value goes through an L1 tile and back in
// through SrcA, as in the stock typecast bf16 -> fp32 program (unpack to SrcA, A2D datacopy): that path does not carry +-inf / NaN the way
// fp32 DST does, so keeping the value in DST (ct_compute.cpp) differs from the stock on those inputs. x * x is the binary_ng SFPU
// mul_binary_tile of the stock multiply.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_x = get_compile_time_arg_val(1);
    constexpr uint32_t cb_xx = get_compile_time_arg_val(2);
    constexpr uint32_t DF_IN = get_compile_time_arg_val(3);
    constexpr uint32_t DF_OUT = get_compile_time_arg_val(4);
    constexpr uint32_t cb_mid = get_compile_time_arg_val(5);
    const uint32_t nt = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_in, cb_mid);
    CircularBuffer in(cb_in), x(cb_x), xx(cb_xx), mid(cb_mid);
    for (uint32_t k = 0; k < nt; ++k) {
        in.wait_front(1);
        mid.reserve_back(1);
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
        reconfig_data_format_srca(cb_in, cb_mid);
        pack_reconfig_data_format(cb_mid, cb_x);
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
        reconfig_data_format_srca(cb_mid, cb_in);
        pack_reconfig_data_format(cb_x, cb_mid);
    }
}
