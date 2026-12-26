// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Stream core BRISC (NoC0): the launch's weight stream. Args: vc, window, endpoints, banks[4], segments; per segment: bank address of
// the stream's first tile, groups, group bytes.
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/common.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/stream_w.hpp"
void kernel_main() {
    const uint32_t ne = get_arg_val<uint32_t>(2), n = get_arg_val<uint32_t>(7);
    ws::Stream s;
    s.init(d::RING, get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(0));
    for (uint32_t e = 0; e < ne; ++e) {
        s.noc[e] = get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(3 + e), 0);
    }
    d::mark(0);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t a = get_arg_val<uint32_t>(8 + 3 * i), g = get_arg_val<uint32_t>(9 + 3 * i), gb = get_arg_val<uint32_t>(10 + 3 * i);
        ne == 1 ? s.run(a, g, gb) : s.run4(a, 0, g, gb);
        d::mark(1 + i);
    }
    s.finish();
}
