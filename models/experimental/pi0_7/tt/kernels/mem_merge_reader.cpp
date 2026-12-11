// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// MEM temporal merge: reader. A core runs (head, tile row) units; per unit it pushes every frame's k and v tiles
// (K * Dt each), then per output frame t >= T0 its q and SDPA-output tiles (Dt each).
// Compile-time args: K, H, Rt (tile rows per head), Dt (tiles per head row), mcol (marker column in tile Dt-1),
//   T0 (first frame written: frames < T0 only provide keys), then the TensorAccessor args (one interleaved layout).
// Runtime args: valid_addr, n_units, per frame t < K (k_addr, v_addr, k_base, v_base, head stride, tile-row stride:
//   tile (h, r, i) of k is k_base + h * sh + r * sr + i), per output frame (q_addr, o_addr, batch index), then per
//   unit (h, r).
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t Rt = get_compile_time_arg_val(2);
    constexpr uint32_t Dt = get_compile_time_arg_val(3);
    constexpr uint32_t mcol = get_compile_time_arg_val(4);
    constexpr uint32_t T0 = get_compile_time_arg_val(5);
    constexpr auto ta = TensorAccessorArgs<6>();

    constexpr uint32_t cb_q = 0, cb_o = 1, cb_k = 2, cb_v = 3, cb_valid = 4, cb_ones = 5, cb_sel = 6;
    const uint32_t tb = get_tile_size(cb_q);
    const uint32_t tbk = get_tile_size(cb_k);  // k / v may be bf8 (received from another chip)
    const uint32_t valid_addr = get_arg_val<uint32_t>(0);
    const uint32_t n_units = get_arg_val<uint32_t>(1);
    constexpr uint32_t F0 = 2, KA = 6, Q0 = F0 + KA * K;  // per-frame k / v args, per-output-frame q / o args
    constexpr uint32_t U0 = Q0 + 3 * (K - T0);

    // constants: validity tiles (one per frame), ones (row-sum scaler), marker-column selector
    {
        const uint32_t tbv = get_tile_size(cb_valid);  // bf16 (q / o may be bf8)
        const auto acc = TensorAccessor(ta, valid_addr, tbv);
        cb_reserve_back(cb_valid, K);
        const uint32_t p = get_write_ptr(cb_valid);
        for (uint32_t j = 0; j < K; ++j) {
            noc_async_read_page(j, acc, p + j * tbv);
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
        auto tile0 = [&](uint32_t b) { return ((b * H + h) * Rt + r) * Dt; };
        cb_reserve_back(cb_k, K * Dt);
        cb_reserve_back(cb_v, K * Dt);
        const uint32_t pk = get_write_ptr(cb_k), pv = get_write_ptr(cb_v);
        for (uint32_t t = 0; t < K; ++t) {
            const uint32_t a = F0 + KA * t;
            const auto ak = TensorAccessor(ta, get_arg_val<uint32_t>(a), tbk);
            const auto av = TensorAccessor(ta, get_arg_val<uint32_t>(a + 1), tbk);
            const uint32_t off = h * get_arg_val<uint32_t>(a + 4) + r * get_arg_val<uint32_t>(a + 5);
            const uint32_t sk = get_arg_val<uint32_t>(a + 2) + off, sv = get_arg_val<uint32_t>(a + 3) + off;
            for (uint32_t i = 0; i < Dt; ++i) {
                noc_async_read_page(sk + i, ak, pk + (t * Dt + i) * tbk);
                noc_async_read_page(sv + i, av, pv + (t * Dt + i) * tbk);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_k, K * Dt);
        cb_push_back(cb_v, K * Dt);
        for (uint32_t t = T0; t < K; ++t) {
            const auto aq = TensorAccessor(ta, get_arg_val<uint32_t>(Q0 + 3 * (t - T0)), tb);
            const auto ao = TensorAccessor(ta, get_arg_val<uint32_t>(Q0 + 3 * (t - T0) + 1), tb);
            const uint32_t s0 = tile0(get_arg_val<uint32_t>(Q0 + 3 * (t - T0) + 2));
            cb_reserve_back(cb_q, Dt);
            cb_reserve_back(cb_o, Dt);
            const uint32_t pq = get_write_ptr(cb_q), po = get_write_ptr(cb_o);
            for (uint32_t i = 0; i < Dt; ++i) {
                noc_async_read_page(s0 + i, aq, pq + i * tb);
                noc_async_read_page(s0 + i, ao, po + i * tb);
            }
            noc_async_read_barrier();
            cb_push_back(cb_q, Dt);
            cb_push_back(cb_o, Dt);
        }
    }
}
