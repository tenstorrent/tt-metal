// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Stream core BRISC (NoC0): the step's weight stream. Args: sync address, vc, window, endpoints, banks[4]; for each of the
// tensors A, M, head: offset of the stream's first tile, groups (0: none), group bytes; then the addresses: A, M of every
// layer, head.
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/common.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/stream_w.hpp"
void kernel_main() {
    const uint32_t sync = get_arg_val<uint32_t>(0), ne = get_arg_val<uint32_t>(3);
    ws::Stream s;
    s.init(d::RING, get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(1));
    for (uint32_t e = 0; e < ne; ++e) {
        s.noc[e] = get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(4 + e), 0);
    }
    d::mark(sync, 0);
    uint32_t next = 17;
    // groups g0 .. g0 + n - 1 of tensor t at address a
    auto run = [&](uint32_t a, uint32_t g0, uint32_t n, uint32_t gb) { ne == 1 ? s.run(a + g0 * gb, n, gb) : s.run4(a, g0, n, gb); };
    auto read = [&](uint32_t t) {
        const uint32_t base = get_arg_val<uint32_t>(next++), a = base + get_arg_val<uint32_t>(8 + 3 * t);
        const uint32_t g = get_arg_val<uint32_t>(9 + 3 * t), gb = get_arg_val<uint32_t>(10 + 3 * t);
#if defined(STALL)  // DRAM idle time by where in the stream it falls: A in 4 parts, M in 13, head
        volatile tt_l1_ptr uint32_t* bin = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync + d::MARKS) + 8 + (t == 0 ? 0 : t == 1 ? 4 : 17);
        const uint32_t part = t == 0 ? 10 : t == 1 ? 12 : g;
#else
        const uint32_t part = g;
#endif
        for (uint32_t o = 0; o < g; o += part) {
            const uint32_t end = g - o < part ? g : o + part;
            [[maybe_unused]] const uint32_t was = s.idle;
            if (t == 0 ? HELPQ : HELP && t == 1) {  // without the helpers' groups: OWN .. KGRP - 1 of gate and of up, AOWN .. AGRP - 1 of QKVG
                const uint32_t m[4] = {0, d::OWN, d::KGRP, d::KGRP + d::OWN}, q[2] = {0, g > d::AGRP ? d::AOWN : 0};
                const uint32_t* at = t ? m : q;
                const uint32_t n = t ? 3 : 2, last = t ? 2 * d::KGRP : g > d::AGRP ? d::AGRP : 0;
                for (uint32_t p = 0; p < n; ++p) {
                    const uint32_t l = p + 1 == n ? last : at[2 * p], h = p + 1 == n ? g : at[2 * p + 1];
                    const uint32_t lo = l > o ? l : o, hi = h < end ? h : end;
                    if (lo < hi) {
                        run(a, lo, hi - lo, gb);
                    }
                }
            } else {
                run(a, o, end - o, gb);
            }
#if defined(STALL)
            *bin = *bin + s.idle - was;
            ++bin;
#endif
        }
    };
    volatile tt_l1_ptr uint32_t* go = d::word(sync, d::P_STATE);
    for (uint32_t l = 0; l < LAYERS; ++l) {
        if constexpr (HELP) {  // the layer before is read: the helpers may start on this one's
            noc_async_writes_flushed();
            *go = *go + 1;
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t at = 17 + 2 * LAYERS + HEAD + 2 * h;
                noc_async_write(reinterpret_cast<uint32_t>(go), get_noc_addr(get_arg_val<uint32_t>(at), get_arg_val<uint32_t>(at + 1), SYNC + 16 * d::F_GO), 4);
            }
        }
        if constexpr (HALVES & 1) {
            read(0);
        }
        if constexpr (HALVES & 2) {
            read(1);
        }
    }
    if constexpr (HEAD) {
        read(2);
    }
    s.finish();
    noc_async_write_barrier();
    d::mark(sync, 1);
}
