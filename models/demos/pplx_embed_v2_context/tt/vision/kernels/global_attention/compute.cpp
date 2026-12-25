// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of global_attention: per segment (rows of one head) all key chunks, see phases.h.
// Compile-time args: St, Kc, max rows. Runtime args: segments, then {head, row, rows} per segment

#include "phases.h"

void kernel_main() {
    constexpr uint32_t St = get_compile_time_arg_val(0);
    constexpr uint32_t Kc = get_compile_time_arg_val(1);
    constexpr uint32_t Rm = get_compile_time_arg_val(2);
    constexpr uint32_t k_cb = tt::CBIndex::c_1;
    constexpr uint32_t v_cb = tt::CBIndex::c_2;
    const uint32_t segments = get_arg_val<uint32_t>(0);
    CircularBuffer cb_q(q_cb), cb_k(k_cb), cb_v(v_cb), cb_acc(acc_cb);

    compute_kernel_hw_startup<SrcOrder::Reverse>(q_cb, k_cb, w_bits_cb);
    for (uint32_t s = 0; s < segments; ++s) {
        const uint32_t rows = get_arg_val<uint32_t>(3 + 3 * s);
        PACK((ckernel::sfpu::exp_bits_init()));
        cb_q.wait_front(2 * Rm);
        cb_acc.reserve_back(3 * Rm);
        for (uint32_t c = 0; c < St; c += Kc) {
            cb_k.wait_front(2 * Kc);
            scores(k_cb, rows, Rm, Kc, Kc);
            cb_k.pop_front(2 * Kc);
            cb_v.wait_front(3 * Kc);
            values(v_cb, rows, Rm, Kc, Kc, c == 0);
            cb_v.pop_front(3 * Kc);
        }
        cb_q.pop_front(2 * Rm);
        normalize(rows, Rm);
    }
}
