// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// iHC hc_pre's mix as ONE program (tt/hy4/ihc_fused.py mix), compute:
//     y[t, c] = sum over i < n of pre[t, i] * x[t, i C + c],   packed as bf16
// in the operations and the order of the op chain it replaces (models/experimental/hy4_preview/tt/ihc.py _mix, then
// the block's typecast), so that the result is that chain's in every bit:
//     acc = pre_0 (*) x_0                          ttnn.multiply, fp32:  mul_binary_tile(lhs = the coefficient)
//     acc = acc + 1.0 * x_i * pre_i,  i = 1 ..     ttnn.addcmul, fp32:   addcmul_tile(acc, x_i, pre_i, 1.0)
//     y = bf16(acc)                                ttnn.typecast:        typecast_tile<Float32, Float16_b>, bf16 pack
// The coefficient tiles arrive spread over the columns (kernels/ihc_bcast.cpp: the software column broadcast the two
// stock ops' readers do on Blackhole, done once for the site), so each is a plain fp32 tile here.
//
// Per unit (tile row r, tile column c) the reader pushes x's n tiles (r, i, c) into cb_x; at the first unit of a
// tile row it pushes the row's n coefficient tiles into cb_coef. One output tile a unit. Both input buffers are
// fp32 with unpack to DEST (the stock ops' setting for fp32 operands); a Float32 DEST holds FOUR tiles: slots 0 .. 2.
//
// compile-time args: [cb_x, cb_coef, cb_out, n, ct];  runtime args (per core): [first unit, end unit]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_coef = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t n = get_compile_time_arg_val(3);
    constexpr uint32_t ct = get_compile_time_arg_val(4);
    constexpr uint32_t ONE = 0x3F800000;  // addcmul's value, 1.0f
    constexpr uint32_t F32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr uint32_t BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
    static_assert(n >= 1);

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t u1 = get_arg_val<uint32_t>(1);
    if (u0 >= u1) {
        return;
    }

    compute_kernel_hw_startup(cb_x, cb_out);

    uint32_t c = u0 % ct;
    bool new_row = true;
    for (uint32_t u = u0; u < u1; ++u) {
        if (new_row) {
            if (u != u0) {
                cb_pop_front(cb_coef, n);  // the previous tile row's coefficients
            }
            cb_wait_front(cb_coef, n);
        }

        cb_wait_front(cb_x, n);
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();
        copy_init(cb_coef);
        copy_tile(cb_coef, 0, 0);
        copy_init(cb_x);
        copy_tile(cb_x, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        for (uint32_t i = 1; i < n; ++i) {
            copy_init(cb_x);
            copy_tile(cb_x, i, 1);
            copy_init(cb_coef);
            copy_tile(cb_coef, i, 2);
            addcmul_tile_init();
            addcmul_tile<DataFormat::Float32>(0, 1, 2, 0, ONE);
        }
        typecast_tile_init<F32, BF16>();
        typecast_tile<F32, BF16>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
        cb_pop_front(cb_x, n);

        new_row = ++c == ct;
        if (new_row) {
            c = 0;
        }
    }
    cb_pop_front(cb_coef, n);
}
