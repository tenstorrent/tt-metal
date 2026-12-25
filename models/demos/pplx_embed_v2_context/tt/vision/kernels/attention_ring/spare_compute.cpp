// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of a spare core of attention_ring: the attention of SPARE_ROWS rows for SPARE_HEADS heads, UNIT keys at a time.
// Compile-time args: St, MathExp

#include "../global_attention/phases.h"
#include "layout.h"
#ifdef ROW_MAX
#include "row_max.h"
#endif

using namespace layout;

void kernel_main() {
    constexpr uint32_t St = get_compile_time_arg_val(0);
    constexpr uint32_t MathExp = get_compile_time_arg_val(1);
    constexpr uint32_t k_cb = 1, v_cb = 2, R = SPARE_ROWS;
    CircularBuffer cb_q(q_cb), cb_k(k_cb), cb_v(v_cb), cb_acc(acc_cb), cb_out(out_cb);
    compute_kernel_hw_startup(k_cb, q_cb, w_bits_cb);
#ifdef ROW_MAX
    static_assert(St % UNIT == 0);
    PACK((ckernel::sfpu::exp_bits_init<true>()));
#else
    PACK((ckernel::sfpu::exp_bits_init()));  // long before the math thread uses it
    MATH((ckernel::sfpu::exp_bits_math_init()));
#endif
    for (uint32_t h = 0; h < SPARE_HEADS; ++h) {
        cb_q.wait_front(2 * R);
        cb_acc.reserve_back(3 * R);
        for (uint32_t c = 0; c < St; c += UNIT) {
            const uint32_t keys = St - c < UNIT ? St - c : UNIT;
            cb_k.wait_front(2 * UNIT);
#ifdef ROW_MAX
            raw_scores(k_cb, R, R, keys, UNIT, 0);
            row_max<UNIT>(R, R, UNIT, c == 0);
            exp_weights(R, R, keys, UNIT, 0);
            if (c > 0) {
                rescale(R, R);
            }
#else
            scores<MathExp>(k_cb, R, R, keys, UNIT);
#endif
            cb_k.pop_front(2 * UNIT);
            cb_v.wait_front(3 * UNIT);
            values(v_cb, R, R, keys, UNIT, c == 0);
            cb_v.pop_front(3 * UNIT);
        }
        cb_q.pop_front(2 * R);
        // As normalize() of phases.h, but without the init of the reciprocal: divide_pair needs none, and it would overwrite
        // the macro of the exponential, which the next head needs again.
        cb_acc.push_back(3 * R);
        cb_acc.wait_front(3 * R);
        reconfig_data_format_srca(acc_cb);
        pack_reconfig_data_format(out_cb);
        pack_width(out_cb, 1);
        copy_init(acc_cb);
        cb_out.reserve_back(2 * R);
        tile_regs_acquire();
        for (uint32_t r = 0; r < R; ++r) {
            copy_sums(r, R, 3 * r);
        }
        for (uint32_t r = 0; r < R; ++r) {
            MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, divide_pair, (0), 3 * r, VectorMode::None)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t r = 0; r < R; ++r) {
            pack_tile(3 * r, out_cb);
            pack_tile(3 * r + 1, out_cb);
        }
        tile_regs_release();
        cb_out.push_back(2 * R);
        cb_acc.pop_front(3 * R);
#ifdef ROW_MAX
        CircularBuffer(max_cb).wait_front(R);
        CircularBuffer(max_cb).pop_front(R);
#endif
    }
}
