// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The selective fetch's home core (select_common.hpp): the phases' leader, the chip's own selected rows (a local
// copy), and the waits for every chip's requests and for every row this chip receives.
#include "select_common.hpp"

void kernel_main() {
    // [pos, out, scr, me, page, requests, data, barrier, expected, go, W, ports, (x, y) x W, (x, y) x ports]
    size_t a = 0;
    (void)get_arg_val<uint32_t>(a++);  // (pos: the workers')
    const uint32_t out = get_arg_val<uint32_t>(a++);
    const uint32_t scr = get_arg_val<uint32_t>(a++);
    const uint32_t me = get_arg_val<uint32_t>(a++);
    const uint32_t page = get_arg_val<uint32_t>(a++);
    const uint32_t sem_req = get_arg_val<uint32_t>(a++);
    const uint32_t sem_data = get_arg_val<uint32_t>(a++);
    const uint32_t sem_bar = get_arg_val<uint32_t>(a++);
    const uint32_t sem_exp = get_arg_val<uint32_t>(a++);
    const uint32_t sem_go = get_arg_val<uint32_t>(a++);
    const uint32_t nw = get_arg_val<uint32_t>(a++);
    const uint32_t np = get_arg_val<uint32_t>(a++);
    const uint32_t xy = a;
    const uint32_t gen = get_common_arg_val<uint32_t>(V_GEN);
    const uint32_t R = rows_r();

    // the go word into the workers (and the ports from phase 2 on)
    auto go = [&](uint32_t phase, bool ports) {
        const uint32_t v = go_value(gen, phase);
        const uint32_t n = nw + (ports ? np : 0);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t x = get_arg_val<uint32_t>(xy + (2 * i)), y = get_arg_val<uint32_t>(xy + (2 * i) + 1);
            noc_inline_dw_write(get_noc_addr(x, y, sem_go), v);
        }
        noc_async_writes_flushed();
    };

    // P1 -> P2: every worker's partial bitmap built
    (void)wait_min(sem_bar, nw);
    take_back(sem_bar, nw);
    go(1, false);
    // P2 -> P3: every owner's request page and rank bases written, the expected count in
    (void)wait_min(sem_bar, nw);
    take_back(sem_bar, nw);
    invalidate_l1_cache();
    const uint32_t expected = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_exp);
    go(2, true);

    // the chip's own rows: its request for owner me (page N + me) -> out rows me R + rank (local NoC copies)
    const uint32_t e = seg_of(me);
    if (e != 0xFu) {
        const uint32_t base_l1 = (get_write_ptr(0) + 63) & ~63u;
        const uint32_t bml1 = base_l1;
        const uint32_t buf = base_l1 + RB;
        const auto S = TensorAccessor(t_args, scr, RB);
        noc_async_read(S.get_noc_addr(N + me), bml1, RB);
        noc_async_read_barrier();
        const auto O = TensorAccessor(t_args, out, page);
        const auto A = TensorAccessor(t_args, get_common_arg_val<uint32_t>(V_ENT + (3 * e)), page);
        const auto B = TensorAccessor(t_args, get_common_arg_val<uint32_t>(V_ENT + (3 * e) + 1), page);
        const uint32_t h = get_common_arg_val<uint32_t>(V_ENT + (3 * e) + 2);
        const uint32_t dst0 = me * R;
        (void)walk_bits(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bml1),
            SL,
            [&](uint32_t i, uint32_t l) {
                noc_async_read(l < h ? A.get_noc_addr(l) : B.get_noc_addr(l), buf + (i * page), page);
            },
            [&](uint32_t j0, uint32_t cnt) {
                noc_async_read_barrier();
                for (uint32_t i = 0; i < cnt; ++i) {
                    noc_async_write(buf + (i * page), O.get_noc_addr(dst0 + j0 + i), page);
                }
                noc_async_write_barrier();
            });
    }

    // P3 (ports): every other chip's request page arrived here
    (void)wait_min(sem_req, N - 1);
    take_back(sem_req, N - 1);
    go(3, true);
    // every row this chip receives from the other owners
    (void)wait_min(sem_data, expected);
    take_back(sem_data, expected);
    take_back(sem_exp, expected);
}
