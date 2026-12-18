// SPDX-License-Identifier: Apache-2.0
// Prefill routed experts, expert-parallel (one core runs whole experts on this chip's hidden slice).
// Reader (NCRISC). Work list per core (runtime args): n_entries, then MAXE x (expert, row_tile_off, mt):
// rows [32*row_tile_off, 32*(row_tile_off+mt)) of X_g (gathered latent rows, bf16 TILE [Npad, 768] interleaved)
// belong to expert `expert`. Weights in the decode layout (tt/moe/layout.py): unit (e, h) = 24 W1 tiles then 24 W2
// tiles at bank h/4, offset e*expert_stride + (h%4)*unit_bytes.
// Streams per entry: X (mt*24 tiles) -> cb_x; for h: W1 unit (24 tiles) -> cb_w1; for n: W2[n, h=0..31] -> cb_w2.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w1 = get_compile_time_arg_val(1);
    constexpr uint32_t cb_w2 = get_compile_time_arg_val(2);
    constexpr uint32_t tb = get_compile_time_arg_val(3);
    constexpr uint32_t MT_MAX = get_compile_time_arg_val(4);
    constexpr uint32_t XCAP = MT_MAX * 24;  // cb_x is pushed whole each entry (keeps the CB pointers aligned)
    constexpr uint32_t unit_bytes = 48 * tb;
    constexpr uint32_t XT = 2048;  // bf16 32x32 tile
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t expert_stride = get_arg_val<uint32_t>(2);
    const uint32_t n_entries = get_arg_val<uint32_t>(3);

    for (uint32_t en = 0; en < n_entries; ++en) {
        const uint32_t e = get_arg_val<uint32_t>(4 + 3 * en);
        const uint32_t row0 = get_arg_val<uint32_t>(5 + 3 * en);
        const uint32_t mt = get_arg_val<uint32_t>(6 + 3 * en);
        cb_reserve_back(cb_x, XCAP);
        uint32_t dst = get_write_ptr(cb_x);
        for (uint32_t p = row0 * 24; p < (row0 + mt) * 24; ++p) {
            noc_async_read(get_noc_addr_from_bank_id<true>(p % 8, x_addr + (p / 8) * XT), dst, XT);
            dst += XT;
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, XCAP);
        const uint32_t ebase = w_addr + e * expert_stride;
        for (uint32_t h = 0; h < 32; ++h) {
            cb_reserve_back(cb_w1, 24);
            noc_async_read(
                get_noc_addr_from_bank_id<true>(h >> 2, ebase + (h & 3) * unit_bytes), get_write_ptr(cb_w1), 24 * tb);
            noc_async_read_barrier();
            cb_push_back(cb_w1, 24);
        }
        for (uint32_t n = 0; n < 24; ++n) {
            cb_reserve_back(cb_w2, 32);
            uint32_t d = get_write_ptr(cb_w2);
            for (uint32_t h = 0; h < 32; ++h) {
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(h >> 2, ebase + (h & 3) * unit_bytes + (24 + n) * tb), d, tb);
                d += tb;
            }
            noc_async_read_barrier();
            cb_push_back(cb_w2, 32);
        }
    }
}
