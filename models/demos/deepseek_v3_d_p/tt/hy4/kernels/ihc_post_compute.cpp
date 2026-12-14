// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// iHC hc_post as ONE program (tt/hy4/ihc_fused.py post), compute:
//     new[t, j C + c] = x[t, j C + c] + post[t, j] * h[t, c],   fp32, h the sublayer's bf16 output
// in the operations of the op chain it replaces (the block's typecast of h to fp32, then
// models/experimental/hy4_preview/tt/ihc.py hc_post: a column-broadcast multiply a stream, a concat, an add), so
// that the result is that chain's in every bit:
//     h32 = fp32(h)                    ttnn.typecast bf16 -> fp32: copy_tile into the Float32 DEST (no SFPU step)
//     p_j = post_j (*) h32             ttnn.multiply, fp32:        mul_binary_tile(lhs = the coefficient, rhs = h32)
//     new_j = x_j + p_j                ttnn.add, fp32:             add_binary_tile(lhs = the stream, rhs = p_j)
// The coefficient tiles arrive spread over the columns (kernels/ihc_bcast.cpp), plain fp32 tiles.
//
// Per unit (tile row r, tile column c) the reader pushes h's tile (r, c) into cb_h and x's n tiles (r, j, c) into
// cb_x; at the first unit of a tile row the row's n coefficient tiles into cb_coef. n output tiles a unit, two an
// acquire (a Float32 DEST holds FOUR tiles: slot 3 = h32, slot 1 = the coefficient and the product, slots 0 and 2 =
// the two results). cb_x and cb_coef are fp32 with unpack to DEST; cb_h is bf16 (through SrcA, as the typecast's).
//
// compile-time args: [cb_x, cb_coef, cb_out, n, ct, cb_h];  runtime args (per core): [first unit, end unit]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_coef = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t n = get_compile_time_arg_val(3);
    constexpr uint32_t ct = get_compile_time_arg_val(4);
    constexpr uint32_t cb_h = get_compile_time_arg_val(5);
    static_assert(n % 2 == 0, "two streams an acquire");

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

        cb_wait_front(cb_h, 1);
        cb_wait_front(cb_x, n);
        for (uint32_t j0 = 0; j0 < n; j0 += 2) {
            cb_reserve_back(cb_out, 2);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_x, cb_h);
            copy_init(cb_h);
            copy_tile(cb_h, 0, 3);
            reconfig_data_format_srca(cb_h, cb_x);
            for (uint32_t q = 0; q < 2; ++q) {
                const uint32_t j = j0 + q;
                const uint32_t o = 2 * q;
                copy_init(cb_coef);
                copy_tile(cb_coef, j, 1);
                mul_binary_tile_init();
                mul_binary_tile(1, 3, 1);
                copy_init(cb_x);
                copy_tile(cb_x, j, o);
                add_binary_tile_init();
                add_binary_tile<ckernel::DstRoundingMode::NearestEven>(
                    o, 1, o);  // (binary_ng's call; fp32: no narrowing)
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            pack_tile(2, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 2);
        }
        cb_pop_front(cb_x, n);
        cb_pop_front(cb_h, 1);

        new_row = ++c == ct;
        if (new_row) {
            c = 0;
        }
    }
    cb_pop_front(cb_coef, n);
}
