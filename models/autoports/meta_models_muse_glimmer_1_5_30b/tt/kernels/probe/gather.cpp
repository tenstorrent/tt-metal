// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// All-gather among the 26 stream cores on one NoC, IT times. L1 at `base`: 64 flags of 16 B, then 26 slices of `len` bytes.
// MODE 0: every core multicasts its slice to both rectangles at once. 1: the same, one core after the other.
// 2: slices go to collector 0, which multicasts them in order to both rectangles. 3: to both collectors, each serving one
// rectangle. 4: collector 0 multicasts one rectangle that spans both strips.
#include "api/dataflow/dataflow_api.h"
constexpr uint32_t MODE = get_compile_time_arg_val(0), IT = get_compile_time_arg_val(1), GRP = get_compile_time_arg_val(2);
void kernel_main() {
    uint32_t a = 0;
    const uint32_t base = get_arg_val<uint32_t>(a++), len = get_arg_val<uint32_t>(a++), me = get_arg_val<uint32_t>(a++);
    const uint32_t strip = get_arg_val<uint32_t>(a++);  // rectangle this core is in (2: none)
    uint64_t rect[3], col[2];
    for (auto& r : rect) {
        const uint32_t x0 = get_arg_val<uint32_t>(a++), y0 = get_arg_val<uint32_t>(a++);
        const uint32_t x1 = get_arg_val<uint32_t>(a++), y1 = get_arg_val<uint32_t>(a++);
        r = get_noc_multicast_addr(x0, y0, x1, y1, 0);
    }
    for (auto& c : col) {
        const uint32_t x = get_arg_val<uint32_t>(a++), y = get_arg_val<uint32_t>(a++);
        c = get_noc_addr(x, y, 0);
    }
    const uint32_t wide = get_arg_val<uint32_t>(a++);  // receivers of the spanning rectangle
    auto flag = [&](uint32_t i) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + 16 * i); };
    auto wait = [&](uint32_t i, uint32_t v) {
        do {
            invalidate_l1_cache();
        } while (*flag(i) < v);
    };
    const uint32_t data = base + 1024;
    auto cast = [&](uint32_t r, uint32_t addr, uint32_t n, uint32_t f) {
        const uint32_t dests = r == 2 ? wide : (r == strip ? 29 : 30);
        noc_async_write_multicast(addr, rect[r] | addr, n, dests);
        noc_semaphore_set_multicast(base + 16 * f, rect[r] | (base + 16 * f), dests);
    };
    uint64_t t0 = 0;
    for (uint32_t it = 1; it <= IT + 1; ++it) {
        if (it == 2) {
            t0 = get_timestamp();
        }
        if (me < 26) {
            const uint32_t mine = data + me * len;
            if constexpr (MODE < 2) {
                if (MODE == 1 && me) {
                    wait(me - 1, it);
                }
                *flag(me) = it;
                cast(0, mine, len, me);
                cast(1, mine, len, me);
                for (uint32_t s = 0; s < 26; ++s) {
                    wait(s, it);
                }
            } else {
                *flag(me) = it;
                for (uint32_t c = 0; c < (MODE == 3 ? 2 : 1); ++c) {
                    noc_async_write(mine, col[c] | mine, len);
                    noc_async_write(base + 16 * me, col[c] | (base + 16 * me), 4);
                }
                wait(32, it * 26);  // the collector's progress in slices
            }
        } else if (MODE >= 2 && (me == 26 || MODE == 3)) {  // collectors: groups of GRP slices, flag 32 = slices sent
            for (uint32_t s = 0; s < 26; s += GRP) {
                const uint32_t n = s + GRP > 26 ? 26 - s : GRP;
                for (uint32_t k = s; k < s + n; ++k) {
                    wait(k, it);
                }
                noc_async_writes_flushed();  // the counter below may still be leaving
                *flag(32) = s + n == 26 ? it * 26 : (it - 1) * 26 + s + n;
                if constexpr (MODE == 2) {
                    cast(0, data + s * len, n * len, 32);
                    cast(1, data + s * len, n * len, 32);
                } else {
                    cast(MODE == 4 ? 2 : me - 26, data + s * len, n * len, 32);
                }
            }
        }
    }
    *flag(40) = static_cast<uint32_t>(get_timestamp() - t0);
    noc_async_full_barrier();
}
