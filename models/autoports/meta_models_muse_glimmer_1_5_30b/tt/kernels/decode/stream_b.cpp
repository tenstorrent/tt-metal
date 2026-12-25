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
    auto read = [&](uint32_t t) {
        const uint32_t base = get_arg_val<uint32_t>(next++), a = base + get_arg_val<uint32_t>(8 + 3 * t);
        const uint32_t g = get_arg_val<uint32_t>(9 + 3 * t), gb = get_arg_val<uint32_t>(10 + 3 * t);
        ne == 1 ? s.run(a, g, gb) : s.run4(a, g, gb);
    };
    for (uint32_t l = 0; l < LAYERS; ++l) {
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
    d::mark(sync, 1);
}
