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
    s.init(d::KRING, 4, P & 3);
    for (uint32_t b = 0; b < 8; ++b) {
        s.noc[b] = get_noc_addr_from_bank_id<true>(b, 0);
    }
    for (uint32_t l = 0; l < LAYERS; ++l) {
        for (uint32_t u = 0; u < NV; ++u) {
            const d::Range r = d::range(l, d::position(u));
            const uint32_t C = d::logical(P, u);
            for (uint32_t j = d::first_block(r, C); j <= r.hi; j += d::SDPA) {
                const uint32_t p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pt)[u * PT_W + j / d::SDPA];
                s.block(p % 8, get_arg_val<uint32_t>(kv + l) + p / 8 * d::KVB, d::KVB);
            }
        }
    }
    s.finish();
}
