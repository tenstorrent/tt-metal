// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Walk core, NCRISC: from every live group's anchor, row by row, the best candidate after the one chosen before; the drafts into the record
// (its field of tokens) and all rows' tokens into the sampler's `tokens`. Args: that field, tokens.
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/common.hpp"
void kernel_main() {
    const uint32_t rec = get_arg_val<uint32_t>(0), tokens = get_arg_val<uint32_t>(1), n = d::launch(), base = d::addr(0);
    d::await_inputs(n);
    uint32_t cur = 0;
    for (uint32_t r = 0; r < ROWS; ++r) {
        if (d::is_leader(r)) {
            cur = 0;
            continue;
        }
        d::wait_ge(d::F_NEXT + r, n);
        if (d::npos(d::leader(r)) >= 0) {
            cur = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(base + 80 * r + 64)[cur];
            d::at(rec)[r] = d::at(base + 80 * r)[cur];
        }
    }
    for (uint32_t r = 0; r < (d::TWO ? 32 : 16); ++r) {
        d::at(tokens)[r] = d::at(rec)[r];
    }
    d::mark(0);
}
