// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// SDPA core P, BRISC (NoC0): reads the KV blocks this core will need, layer by layer, user by user, ahead of the queries.
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/common.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/stream_w.hpp"
void kernel_main() {
    const uint32_t P = get_arg_val<uint32_t>(0), table = get_arg_val<uint32_t>(1), kv = 2;  // then one KV address per layer
    const uint32_t pt = get_write_ptr(d::PT);
    const auto t = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), table, PT_PAGE);
    if constexpr (d::TWO) {  // the host has row u's entries of logical core C in page (C + 4 u) % 64; which core it is depends on the positions
        d::await_inputs();
        d::place();
        for (uint32_t k = 0; k < 2; ++k) {
            for (uint32_t u = 0, e; u < NV; u = e) {
                e = d::unit_end(k, u);
                const d::Range r = d::span(k, u, e);
                const uint32_t C = d::logical(P, k, u), first = d::first_block(r, C) / d::SDPA, n = d::n_blocks(r, C), from = first / 16 * 16;
                if (n) {
                    const uint64_t page = t.get_noc_addr((C + 4 * u) % d::SDPA, 4 * (u * PT_W + from));
                    noc_async_read(page, pt + 4 * d::entry(k, u, from * d::SDPA), ((first + n - 1) / 16 * 16 + 16 - from) * 4);
                }
            }
        }
    } else {
        noc_async_read(t.get_noc_addr(P), pt, PT_PAGE);
    }
    noc_async_read_barrier();
    cb_reserve_back(d::PT, 1);
    cb_push_back(d::PT, 1);
    if constexpr (!d::TWO) {
        d::await_inputs();
    }
    ws::Stream s;
    s.init(d::KRING, KVWIN, P & 3);  // over both NoCs (sdpa_n.cpp only writes on NoC1)
    for (uint32_t b = 0; b < 8; ++b) {
        s.noc[b] = get_noc_addr_from_bank_id<true>(b, 0);
        s.noc1[b] = get_noc_addr_from_bank_id<true>(b, 0, 1);
    }
    // helper of a stream core: groups g0 .. g0 + n - 1 of gate and of up, read once the streams have nothing left to read (the
    // attention's activations are out: every weight of the layer before has been used)
    ws::Stream w;
    uint32_t h = kv + LAYERS;
    const uint32_t n = HELP ? get_arg_val<uint32_t>(h++) : 0, g0 = n ? get_arg_val<uint32_t>(h++) : 0;
    const uint32_t ne = n ? get_arg_val<uint32_t>(h++) : 0, vc = n ? get_arg_val<uint32_t>(h++) : 0;
    volatile tt_l1_ptr uint32_t* st = d::word(SYNC, d::STATE);
    const uint32_t gathers = st[0];
    if (n) {
        w.tid0 = 9;
        w.init(d::HRING, 4, vc);
        for (uint32_t e = 0; e < ne; ++e) {
            w.noc[e] = get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(h + e), 0);
        }
        h += 4;
    }
    for (uint32_t l = 0; l < LAYERS; ++l) {
        d::mark_layer(l);
        const bool global = d::is_global(l);
        for (uint32_t u = 0, e; u < NV; u = e) {
            e = d::unit_end(global, u);
            const d::Range r = d::span(global, u, e);
            const uint32_t C = d::logical(P, global, u);
            for (uint32_t j = d::first_block(r, C); j <= r.hi; j += d::SDPA) {
                const uint32_t p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pt)[d::entry(global, u, j)];
#if defined(NOKV)  // timing of the compute alone: blocks arrive at once, unread
                (void)p;
                while (!s.room(d::KVB / 64)) {
                }
                s.issued += d::KVB / 64;
                *get_cb_tiles_received_ptr(d::KRING) += d::KVB / 64;
                continue;
#endif
                s.block(p % 8, get_arg_val<uint32_t>(kv + l) + p / 8 * d::KVB, d::KVB, ws::Stream::FREER);
            }
        }
        if (n) {
            volatile tt_l1_ptr uint32_t* f = d::word(SYNC, d::F_COL);
            do {
                invalidate_l1_cache();
                s.retire();
            } while (static_cast<int32_t>(*f - (gathers + 3 * l + 1) * d::STREAMS) < 0);
            s.drain();
            d::mark(SYNC, 2);
            const uint32_t a = get_arg_val<uint32_t>(h + l), gb = UM * 64;
            for (uint32_t m = 0; m < 2; ++m) {
                const uint32_t g = m * d::KGRP + g0;
                ne == 1 ? w.run(a + g * gb, n, gb) : w.run4(a, g, n, gb);
            }
            w.drain();
            d::mark(SYNC, 3);
        }
    }
    st[0] = gathers + 3 * LAYERS + HEAD;
    s.finish(true);
}
