// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// causal_conv1d_silu reader (op.py). Per unit u (ct = u / B, sequence b = u % B): the 4 tap tiles of ct when ct
// changes, then the St input tiles of (b, ct) in batches of BATCH, and for each input tile x[t] the three row-shifted
// tiles x[t-1], x[t-2], x[t-3] built in L1 from x[t] and its predecessor tile (the zero tile at the sequence start).
// fp32 TILE = 4 faces of 16 x 16 (face f = 2 * (row / 16) + col / 16), a face row = 64 contiguous bytes, so a shift by
// k rows is 8 contiguous row runs per tile: bit-exact local NoC copies.
// Compile-time: St, Ct, B, BATCH. Runtime: x address, tap-tile address, first unit, unit count.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t CB_X = 0;
constexpr uint32_t CB_S = 1;
constexpr uint32_t CB_W = 2;
constexpr uint32_t CB_ZERO = 3;
constexpr uint32_t T = 4096;     // fp32 tile bytes
constexpr uint32_t FACE = 1024;  // fp32 face bytes
constexpr uint32_t ROW = 64;     // fp32 face row bytes

// dst rows r = prev/cur concatenated row (32 + r - k): rows 0..k-1 from prev rows 32-k..31, rows k..31 from cur
FORCE_INLINE void shift_tile(uint32_t dst, uint32_t prev, uint32_t cur, uint32_t k) {
    const uint32_t a = k * ROW;
    const uint32_t rest = (16 - k) * ROW;
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t top = h * FACE;
        const uint32_t bot = (2 + h) * FACE;
        noc_async_read(get_noc_addr(prev + bot + rest), dst + top, a);  // rows 0..k-1    <- prev rows 32-k..31
        noc_async_read(get_noc_addr(cur + top), dst + top + a, rest);   // rows k..15     <- cur rows 0..15-k
        noc_async_read(get_noc_addr(cur + top + rest), dst + bot, a);   // rows 16..15+k  <- cur rows 16-k..15
        noc_async_read(get_noc_addr(cur + bot), dst + bot + a, rest);   // rows 16+k..31  <- cur rows 16..31-k
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t St = get_compile_time_arg_val(0);
    constexpr uint32_t Ct = get_compile_time_arg_val(1);
    constexpr uint32_t B = get_compile_time_arg_val(2);
    constexpr uint32_t BATCH = get_compile_time_arg_val(3);
    static_assert(St % BATCH == 0, "a batch must not cross a sequence");
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t u0 = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3);
    if (n == 0) {
        return;
    }
    const auto xg = TensorAccessor(tensor_accessor::make_interleaved_dspec</*is_dram=*/true>(), x_addr, T);
    const auto wg = TensorAccessor(tensor_accessor::make_interleaved_dspec</*is_dram=*/true>(), w_addr, T);

    // the zero predecessor of every sequence's first tile (reader-private scratch, never pushed)
    cb_reserve_back(CB_ZERO, 1);
    const uint32_t zero = get_write_ptr(CB_ZERO);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < T; off += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, zero + off, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();

    uint32_t cur_ct = 0xFFFFFFFFu;
    for (uint32_t u = u0; u < u0 + n; ++u) {
        const uint32_t ct = u / B;
        const uint32_t b = u % B;
        if (ct != cur_ct) {  // the compute pops the previous ct's taps first
            cur_ct = ct;
            cb_reserve_back(CB_W, 4);
            const uint32_t w = get_write_ptr(CB_W);
            for (uint32_t j = 0; j < 4; ++j) {
                noc_async_read(wg.get_noc_addr(j * Ct + ct), w + j * T, T);
            }
            noc_async_read_barrier();
            cb_push_back(CB_W, 4);
        }
        uint32_t prev = zero;
        for (uint32_t st0 = 0; st0 < St; st0 += BATCH) {
            // CB_X holds 2 batches: this batch never overwrites the previous batch, whose last tile is `prev`
            cb_reserve_back(CB_X, BATCH);
            const uint32_t xw = get_write_ptr(CB_X);
            for (uint32_t j = 0; j < BATCH; ++j) {
                noc_async_read(xg.get_noc_addr((b * St + st0 + j) * Ct + ct), xw + j * T, T);
            }
            cb_reserve_back(CB_S, 3 * BATCH);
            const uint32_t sw = get_write_ptr(CB_S);
            noc_async_read_barrier();
            for (uint32_t j = 0; j < BATCH; ++j) {
                const uint32_t cur = xw + j * T;
                for (uint32_t k = 1; k <= 3; ++k) {
                    shift_tile(sw + (3 * j + k - 1) * T, prev, cur, k);
                }
                prev = cur;
            }
            noc_async_read_barrier();
            cb_push_back(CB_X, BATCH);
            cb_push_back(CB_S, 3 * BATCH);
        }
    }
}
