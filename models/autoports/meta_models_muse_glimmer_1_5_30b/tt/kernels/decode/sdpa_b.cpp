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
    noc_async_read(t.get_noc_addr(P), pt, PT_PAGE);
    noc_async_read_barrier();
    cb_reserve_back(d::PT, 1);
    cb_push_back(d::PT, 1);
    d::await_inputs();
    ws::Stream s;
    uint32_t other = 0;  // every second block comes over NoC1 (sdpa_n.cpp only writes there)
    s.init(d::KRING, 4, P & 3);
    for (uint32_t b = 0; b < 8; ++b) {
        s.noc[b] = get_noc_addr_from_bank_id<true>(b, 0);
        s.noc1[b] = get_noc_addr_from_bank_id<true>(b, 0, 1);
    }
    // helper of a stream core: its groups of QKVG (none for streams 24, 25), gate and up; the stream core says when a layer's may be
    // read (it has nothing of the layer before left to read)
    ws::Stream w;
    uint32_t h = kv + LAYERS;
    const uint32_t n = HELP ? get_arg_val<uint32_t>(h++) : 0, g0 = n ? get_arg_val<uint32_t>(h++) : 0;
    const uint32_t ne = n ? get_arg_val<uint32_t>(h++) : 0, vc = n ? get_arg_val<uint32_t>(h++) : 0;
    volatile tt_l1_ptr uint32_t* st = d::word(SYNC, d::STATE);
    uint32_t layer = st[0];
    const uint32_t part = n ? get_arg_val<uint32_t>(h++) : 0, a_lines = n ? get_arg_val<uint32_t>(h++) : 0;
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
        if (n) {
            volatile tt_l1_ptr uint32_t* f = d::word(SYNC, d::F_GO);
            ++layer;
            do {
                invalidate_l1_cache();
                s.retire();
            } while (static_cast<int32_t>(*f - layer) < 0);
            d::mark(SYNC, 0);
            if (a_lines) {
                s.drain();
                w.run(get_arg_val<uint32_t>(h + l) + (d::AOWN + (part ? d::AA : 0)) * UA * 64, part ? d::AB : d::AA, UA * 64);
                w.drain();
                d::mark(SYNC, 1);
            }
        }
        for (uint32_t u = 0; u < NV; ++u) {
            const d::Range r = d::range(l, d::position(u));
            const uint32_t C = d::logical(P, u);
            for (uint32_t j = d::first_block(r, C); j <= r.hi; j += d::SDPA) {
                const uint32_t p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pt)[u * PT_W + j / d::SDPA];
#if defined(NOKV)  // timing of the compute alone: blocks arrive at once, unread
                (void)p;
                while (!s.room(d::KVB / 64)) {
                }
                s.issued += d::KVB / 64;
                *get_cb_tiles_received_ptr(d::KRING) += d::KVB / 64;
                continue;
#endif
                other ^= 1;
                s.block(p % 8, get_arg_val<uint32_t>(kv + l) + p / 8 * d::KVB, d::KVB, other);
            }
        }
        if (n) {
            s.drain();
            d::mark(SYNC, 2);
            const uint32_t a = get_arg_val<uint32_t>(h + LAYERS + l), gb = UM * 64;
            for (uint32_t m = 0; m < 2; ++m) {
                const uint32_t g = m * d::KGRP + g0;
                ne == 1 ? w.run(a + g * gb, n, gb) : w.run4(a, g, n, gb);
            }
            w.drain();
            d::mark(SYNC, 3);
        }
    }
    st[0] = layer;
    s.finish(true);
}
