// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GDN stage entry points for the fused-program builder (tt/mk/builder.py; Python side tt/mk/gdn_stage.py GdnMk).
// Inlined after gdn.hpp (Stage.headers = ("stages/gdn.hpp", "stages/gdn_mk.hpp")); builder-only (uses qmk::mark).
// Config C (builder-emitted constexpr uint32_t): the gdn.hpp config members plus RT (runtime-arg offset), MARK.
// Runtime args from C::RT (the same array for the three RISCs):
//   0 head, 1 blk, 2 b0, 3 bstep, 4 nb, 5 in addr, 6 conv, 7 hc, 8 state, 9 out addr, 10 in_x, 11 in_y, 12 out_x,
//   13 out_y, 14 wait target (cumulative, on the in holder's WAIT_SEM), 15 n_cons, 16.. peers (x, y) x (SPLIT - 1),
//   then the consumers (x, y) x n_cons (SIGNAL_SEM += 1 on each when this core's output rows have landed), then
//   (C::POS) the position tensor's address, then (IN_MODE 2) the input holders (x, y) x IN_H
#pragma once

template <class C>
FORCE_INLINE GdnRt gdn_mk_rt() {
    GdnRt a{};
    const uint32_t r = C::RT;
    a.head = get_arg_val<uint32_t>(r + 0);
    a.blk = get_arg_val<uint32_t>(r + 1);
    a.b0 = get_arg_val<uint32_t>(r + 2);
    a.bstep = get_arg_val<uint32_t>(r + 3);
    a.nb = get_arg_val<uint32_t>(r + 4);
    a.in_addr = get_arg_val<uint32_t>(r + 5);
    a.conv_addr = get_arg_val<uint32_t>(r + 6);
    a.hc_addr = get_arg_val<uint32_t>(r + 7);
    a.s_addr = get_arg_val<uint32_t>(r + 8);
    a.out_addr = get_arg_val<uint32_t>(r + 9);
    a.in_x = get_arg_val<uint32_t>(r + 10);
    a.in_y = get_arg_val<uint32_t>(r + 11);
    a.out_x = get_arg_val<uint32_t>(r + 12);
    a.out_y = get_arg_val<uint32_t>(r + 13);
    a.wait_target = get_arg_val<uint32_t>(r + 14);
    a.n_cons = get_arg_val<uint32_t>(r + 15);
    a.peers_arg0 = r + 16;
    a.cons_arg0 = r + 16 + 2 * (C::SPLIT - 1);
    a.xbase = 0;
    a.pos_addr = C::POS ? get_arg_val<uint32_t>(a.cons_arg0 + 2 * a.n_cons) : 0;  // after the consumers
    const uint32_t r_sel = a.cons_arg0 + 2 * a.n_cons + (C::POS ? 1 : 0);
    a.sel_addr = C::SEL ? get_arg_val<uint32_t>(r_sel) : 0;  // the slot selector (speculative decoding)
    a.hold_arg0 = r_sel + (C::SEL ? 1 : 0);                   // IN_MODE 2: holders (x, y)
    return a;
}

#if defined(COMPILE_FOR_BRISC)
template <class C>
FORCE_INLINE void gdn_mk_reader() {
    gdn_reader<C>(gdn_mk_rt<C>());
    qmk::mark(C::MARK);
}
#endif
#if defined(COMPILE_FOR_NCRISC)
template <class C>
FORCE_INLINE void gdn_mk_writer() {
    gdn_writer<C>(gdn_mk_rt<C>());
    qmk::mark(C::MARK);
}
#endif
#if defined(COMPILE_FOR_TRISC)
template <class C>
FORCE_INLINE void gdn_mk_compute() {
    gdn_compute<C>(get_arg_val<uint32_t>(C::RT + 4), get_arg_val<uint32_t>(C::RT + 1));
    qmk::mark(C::MARK);
}
#endif
