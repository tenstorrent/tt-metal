// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Test of decode/stream_w.hpp: the whole step's weight stream. Args: result address, vc, window, n endpoints, bank ids[4],
// entries, then per entry: bank address of the stream's first tile, groups, group bytes.
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/stream_w.hpp"
void kernel_main() {
    const uint32_t res = get_arg_val<uint32_t>(0), ne = get_arg_val<uint32_t>(3), n = get_arg_val<uint32_t>(8);
    ws::Stream s;
    s.init(1, get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(1));
    for (uint32_t e = 0; e < ne; ++e) {
        s.noc[e] = get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(4 + e), 0);
    }
    volatile tt_l1_ptr uint32_t* r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(res);
    r[0] = static_cast<uint32_t>(get_timestamp());
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t a = get_arg_val<uint32_t>(9 + 3 * i), g = get_arg_val<uint32_t>(10 + 3 * i);
        const uint32_t gb = get_arg_val<uint32_t>(11 + 3 * i);
        ne == 1 ? s.run(a, g, gb) : s.run4(a, g, gb);
    }
    s.finish();
    r[1] = static_cast<uint32_t>(get_timestamp());
}
