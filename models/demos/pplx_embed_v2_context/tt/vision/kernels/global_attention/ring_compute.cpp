// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Compute of rope_attention. First the rotary of this core's rows: x = [q0 q1 k0 k1 v0 v1], r = [cos sin -sin 1]
//   q, k: out0 = x0 cos - x1 sin, out1 = x1 cos + x0 sin;  v: out = v
// into the query buffer and this core's own key / value chunk, then the attention over the own chunk and the chunks
// of the other cores of the head as they come around the ring (phases.h).
// Compile-time args: St, M (cores per head), Kc = max rows, MathExp (see phases.h). Runtime args: position in the ring

#include "api/compute/eltwise_binary.h"
#include "phases.h"

constexpr uint32_t k_cb = tt::CBIndex::c_1;
constexpr uint32_t v_cb = tt::CBIndex::c_2;
constexpr uint32_t own_k_cb = tt::CBIndex::c_6;
constexpr uint32_t own_v_cb = tt::CBIndex::c_7;
constexpr uint32_t x_cb = tt::CBIndex::c_8;
constexpr uint32_t r_cb = tt::CBIndex::c_9;
constexpr uint32_t ones_cb = tt::CBIndex::c_10;  // flow control only: the ones tiles are in place

void kernel_main() {
    constexpr uint32_t St = get_compile_time_arg_val(0);
    constexpr uint32_t M = get_compile_time_arg_val(1);
    constexpr uint32_t Kc = get_compile_time_arg_val(2);
    constexpr uint32_t MathExp = get_compile_time_arg_val(3);
    const uint32_t me = get_arg_val<uint32_t>(0);
    auto rows_of = [](uint32_t m) { return St / M + (m < St % M ? 1 : 0); };
    const uint32_t rows = rows_of(me);
    enum { COS, SIN, NEG_SIN, ONE };
    CircularBuffer cb_q(q_cb), cb_k(k_cb), cb_v(v_cb), cb_acc(acc_cb), cb_x(x_cb), cb_r(r_cb);
    CircularBuffer cb_own_k(own_k_cb), cb_own_v(own_v_cb), cb_ones(ones_cb);

    compute_kernel_hw_startup(x_cb, r_cb, q_cb);
    PACK((ckernel::sfpu::exp_bits_init()));  // long before the math thread uses it: the rotary comes first
    MATH((ckernel::sfpu::exp_bits_math_init()));
    {
        ZONE("ROPE");
        cb_q.reserve_back(2 * Kc);
        cb_own_k.reserve_back(2 * Kc);
        cb_own_v.reserve_back(3 * Kc);
        mul_init(x_cb, r_cb);
        for (uint32_t r = 0; r < rows; ++r) {
            cb_x.wait_front(6);
            cb_r.wait_front(4);
            tile_regs_acquire();
            for (uint32_t s = 0; s < 4; s += 2) {
                mul_tiles(x_cb, r_cb, s, COS, s);
                mul_tiles(x_cb, r_cb, s + 1, NEG_SIN, s);
                mul_tiles(x_cb, r_cb, s + 1, COS, s + 1);
                mul_tiles(x_cb, r_cb, s, SIN, s + 1);
            }
            mul_tiles(x_cb, r_cb, 4, ONE, 4);
            mul_tiles(x_cb, r_cb, 5, ONE, 5);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, q_cb, 2 * r);
            pack_tile<true>(1, q_cb, 2 * r + 1);
            pack_tile<true>(2, own_k_cb, r);
            pack_tile<true>(3, own_k_cb, Kc + r);
            pack_tile<true>(4, own_v_cb, 3 * r);
            pack_tile<true>(5, own_v_cb, 3 * r + 1);
            tile_regs_release();
            cb_x.pop_front(6);
            cb_r.pop_front(4);
        }
        cb_ones.wait_front(1);
        cb_q.push_back(2 * Kc);
        cb_own_k.push_back(2 * Kc);
        cb_own_v.push_back(3 * Kc);
    }
    cb_q.wait_front(2 * Kc);
    cb_acc.reserve_back(3 * Kc);
    // The own chunk stays in its buffers: the reader passes it on.
    cb_own_k.wait_front(2 * Kc);
    cb_own_v.wait_front(3 * Kc);
    scores<MathExp>(own_k_cb, rows, Kc, rows, Kc);
    values(own_v_cb, rows, Kc, rows, Kc, true);
    for (uint32_t t = 1; t < M; ++t) {
        const uint32_t keys = rows_of(me >= t ? me - t : me + M - t);
        cb_k.wait_front(2 * Kc);
        scores<MathExp>(k_cb, rows, Kc, keys, Kc);
        cb_k.pop_front(2 * Kc);
        cb_v.wait_front(3 * Kc);
        values(v_cb, rows, Kc, keys, Kc, false);
        cb_v.pop_front(3 * Kc);
    }
    normalize(rows, Kc);
}
