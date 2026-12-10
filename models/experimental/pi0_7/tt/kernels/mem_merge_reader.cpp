// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// MEM temporal merge: reader. A core runs (head, tile row) units; per unit it pushes every frame's k and v tiles
// (K * Dt each), then per frame t its q and SDPA-output tiles (Dt each). Frame t lives in chunk t / B, batch t % B.
// Compile-time args: K, B, H, Rt (tile rows per head), Dt (tiles per head row), mcol (marker column in tile Dt-1),
//   then the TensorAccessor args (all head tensors share one interleaved layout).
// Runtime args: valid_addr, n_units, then NC addresses each of q, k, v, o (NC = K / B), then per unit (h, r).
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t B = get_compile_time_arg_val(1);
    constexpr uint32_t H = get_compile_time_arg_val(2);
    constexpr uint32_t Rt = get_compile_time_arg_val(3);
    constexpr uint32_t Dt = get_compile_time_arg_val(4);
    constexpr uint32_t mcol = get_compile_time_arg_val(5);
    constexpr auto ta = TensorAccessorArgs<6>();
    constexpr uint32_t NC = K / B;

    constexpr uint32_t cb_q = 0, cb_o = 1, cb_k = 2, cb_v = 3, cb_valid = 4, cb_ones = 5, cb_sel = 6;
    const uint32_t tb = get_tile_size(cb_q);
    const uint32_t valid_addr = get_arg_val<uint32_t>(0);
    const uint32_t n_units = get_arg_val<uint32_t>(1);
    constexpr uint32_t A0 = 2;  // q addrs at A0, k at A0 + NC, v at A0 + 2 NC, o at A0 + 3 NC
    constexpr uint32_t U0 = A0 + 4 * NC;

    // constants: validity tiles (one per frame), ones (row-sum scaler), marker-column selector
    {
        const auto acc = TensorAccessor(ta, valid_addr, tb);
        cb_reserve_back(cb_valid, K);
        const uint32_t p = get_write_ptr(cb_valid);
        for (uint32_t j = 0; j < K; ++j) {
            noc_async_read_page(j, acc, p + j * tb);
        }
        cb_reserve_back(cb_ones, 1);
        cb_reserve_back(cb_sel, 1);
        volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
        volatile tt_l1_ptr uint16_t* s16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_sel));
        for (uint32_t i = 0; i < 512; ++i) {
            o32[i] = 0x3f803f80u;
        }
        for (uint32_t i = 0; i < 1024; ++i) {
            s16[i] = 0;
        }
        // column mcol: faces 0 / 2 hold columns 0..15, faces 1 / 3 columns 16..31
        const uint32_t f0 = mcol < 16 ? 0 : 1, c = mcol % 16;
        for (uint32_t f = f0; f < 4; f += 2) {
            for (uint32_t r = 0; r < 16; ++r) {
                s16[f * 256 + r * 16 + c] = 0x3f80;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_valid, K);
        cb_push_back(cb_ones, 1);
        cb_push_back(cb_sel, 1);
    }

    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t h = get_arg_val<uint32_t>(U0 + 2 * u);
        const uint32_t r = get_arg_val<uint32_t>(U0 + 2 * u + 1);
        auto tile0 = [&](uint32_t t) { return (((t % B) * H + h) * Rt + r) * Dt; };
        cb_reserve_back(cb_k, K * Dt);
        cb_reserve_back(cb_v, K * Dt);
        const uint32_t pk = get_write_ptr(cb_k), pv = get_write_ptr(cb_v);
        for (uint32_t t = 0; t < K; ++t) {
            const auto ak = TensorAccessor(ta, get_arg_val<uint32_t>(A0 + NC + t / B), tb);
            const auto av = TensorAccessor(ta, get_arg_val<uint32_t>(A0 + 2 * NC + t / B), tb);
            for (uint32_t i = 0; i < Dt; ++i) {
                noc_async_read_page(tile0(t) + i, ak, pk + (t * Dt + i) * tb);
                noc_async_read_page(tile0(t) + i, av, pv + (t * Dt + i) * tb);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_k, K * Dt);
        cb_push_back(cb_v, K * Dt);
        for (uint32_t t = 0; t < K; ++t) {
            const auto aq = TensorAccessor(ta, get_arg_val<uint32_t>(A0 + t / B), tb);
            const auto ao = TensorAccessor(ta, get_arg_val<uint32_t>(A0 + 3 * NC + t / B), tb);
            cb_reserve_back(cb_q, Dt);
            cb_reserve_back(cb_o, Dt);
            const uint32_t pq = get_write_ptr(cb_q), po = get_write_ptr(cb_o);
            for (uint32_t i = 0; i < Dt; ++i) {
                noc_async_read_page(tile0(t) + i, aq, pq + i * tb);
                noc_async_read_page(tile0(t) + i, ao, po + i * tb);
            }
            noc_async_read_barrier();
            cb_push_back(cb_q, Dt);
            cb_push_back(cb_o, Dt);
        }
    }
}
