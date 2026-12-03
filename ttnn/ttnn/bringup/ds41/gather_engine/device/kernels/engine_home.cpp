// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The gather engine's home core (engine_common.hpp): the chip's own rows of every quantum (a destination: local DRAM
// runs, owned_home.cpp's copy), and in a drain the arrivals of the drained deadline slots (a mask) (every other chip of
// the group's pages of every piece of the slot), taken back.
#include "engine_common.hpp"

void kernel_main() {
    // [table, me, ctl, cur, slot addr x NSLOT, ci (this core's progress page: 0)]
    const uint32_t table = get_arg_val<uint32_t>(0);
    const uint32_t me = get_arg_val<uint32_t>(1);
    const uint32_t ctl = get_arg_val<uint32_t>(2);
    const uint32_t rdy = get_arg_val<uint32_t>(3);  // (GE.1's cursor word: GZ.1's device ready word)
    const uint32_t ci = get_arg_val<uint32_t>(4 + NSLOT);
    const uint32_t base_l1 = (get_write_ptr(0) + 63) & ~63u;
    const uint32_t desc = base_l1;
    const uint32_t buf = base_l1 + TW * 4;
    const uint32_t scratch = buf + 2 * B * PAYLOAD;
    uint32_t nb_out = 0, nb_page = 0, nb = 1;
    walk(table, ctl, rdy, ci, desc, scratch, [&](volatile tt_l1_ptr uint32_t* w, uint32_t qa, uint32_t qb) {
        const uint32_t k = seg_of(w, me);
        if (k == 0xFu) {
            return;
        }
        const uint32_t lo = w[W_LO + k] > qa ? w[W_LO + k] : qa;
        const uint32_t hi = w[W_HI + k] < qb ? w[W_HI + k] : qb;
        if (hi <= lo) {
            return;
        }
        const uint32_t page = w[W_PAGE], K = w[W_K], axis = w[W_AXIS];
        const auto O = TensorAccessor(t_args, w[W_OUT], page);
        const auto S = TensorAccessor(t_args, w[W_SRC + k], page);
        if (nb_out != w[W_OUT] || nb_page != page) {
            nb = banks_of(O, page);
            nb_out = w[W_OUT];
            nb_page = page;
        }
        const uint32_t base = owner(axis, me) * w[W_R];
        const uint32_t total = n_chunks(lo, hi, nb, K);
        for (uint32_t c0 = 0; c0 < total; c0 += 2 * B) {
            const uint32_t m = total - c0 < 2 * B ? total - c0 : 2 * B;
            uint32_t first, cnt;
            for (uint32_t i = 0; i < m; ++i) {
                chunk_at(c0 + i, lo, hi, nb, K, first, cnt);
                noc_async_read(S.get_noc_addr(first), buf + i * PAYLOAD, cnt * page);
            }
            noc_async_read_barrier();
            for (uint32_t i = 0; i < m; ++i) {
                chunk_at(c0 + i, lo, hi, nb, K, first, cnt);
                noc_async_write(buf + i * PAYLOAD, O.get_noc_addr(base + first), cnt * page);
            }
            noc_async_write_barrier();
        }
    });
    if (get_common_arg_val<uint32_t>(0) != MODE_DRAIN) {
        return;
    }
    // the drained slots (a bit mask): every piece of each, the pages every other chip of the group sends to this chip
    const uint32_t mask = get_common_arg_val<uint32_t>(4);
    const uint32_t np = get_common_arg_val<uint32_t>(6);
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(desc);
    uint32_t expected[NSLOT];
    for (uint32_t s = 0; s < NSLOT; ++s) {
        expected[s] = 0;
    }
    for (uint32_t p = 0; p < np; ++p) {
        load_piece(table, p, desc);
        const uint32_t s = w[W_SLOT];
        if (s >= NSLOT || ((mask >> s) & 1u) == 0) {
            continue;
        }
        const uint32_t k = seg_of(w, me);
        if (k == 0xFu || w[W_HI + k] <= w[W_LO + k]) {
            continue;
        }
        expected[s] += (group_size(w[W_AXIS]) - 1) * (w[W_HI + k] - w[W_LO + k]);
    }
    for (uint32_t s = 0; s < NSLOT; ++s) {
        if (((mask >> s) & 1u) == 0) {
            continue;
        }
        const uint32_t sem = get_arg_val<uint32_t>(4 + s);
        (void)wait_min(sem, expected[s]);  // (bounded: a hang guard, not a result; the bit-identity tests see it)
        take_back(sem, expected[s]);
    }
}
