// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// SDPA core i of KV head x of this chip, BRISC (NoC0): the page-table entries and the K, V blocks of all layers it serves this launch.
// Args: x, i, table address, page size, then [5] tensor addresses of head x.
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/common.hpp"
void kernel_main() {
    const uint32_t i = get_arg_val<uint32_t>(1), page = get_arg_val<uint32_t>(3), n = d::launch(), tmp = d::addr(d::S_E);
    const auto t = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(2), page);
    d::await_inputs(n);
    uint32_t nb = 0, off[d::MAXG];
    for (uint32_t g = 0; g < ROWS; ++g) {
        if (!d::is_leader(g)) {
            continue;
        }
        const int32_t j = d::block_on(d::context(g), g, i);
        if (j >= 0) {  // the decode program's table: page (j + 4 g) % 64, entry g * PT_W + j / 64
            off[nb] = (g * PT_W + j / d::SDPA_T) * 4;
            noc_async_read(t.get_noc_addr((j + 4 * g) % d::SDPA_T) + (off[nb] & ~63u), tmp + 64 * nb, 64);
            ++nb;
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t kv = get_write_ptr(d::KV);
    uint32_t p[d::MAXG];
    for (uint32_t b = 0; b < nb; ++b) {
        p[b] = *d::at(tmp + 64 * b + (off[b] & 63));
        *d::word(d::F_TMP + 8 + b) = p[b];  // for sdpa_n.cpp, which stores rows
    }
    for (uint32_t l = 0; l < 5; ++l) {  // all at once, among the streams' reads; complete layer by layer
        noc_async_read_set_trid(1 + l);
        for (uint32_t b = 0; b < nb; ++b) {
            noc_async_read(get_noc_addr_from_bank_id<true>(p[b] % 8, get_arg_val<uint32_t>(4 + l) + p[b] / 8 * d::KVB), kv + (4 * l + b) * d::KVB, d::KVB);
        }
    }
    for (uint32_t l = 0; l < 5; ++l) {
        noc_async_read_barrier_with_trid(1 + l);
        d::mark(l);
        d::push(d::T_KV);
    }
    noc_async_read_set_trid(0);
}
