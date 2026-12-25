// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// The owner core's four other RISCs: each weighs its share of the merged candidates.
#ifdef COMPILE_FOR_TRISC
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#else
#include "api/dataflow/dataflow_api.h"
#endif
#include "common.hpp"

void kernel_main() {
    using namespace sampler;
    const uint32_t scratch = get_arg_val<uint32_t>(0), params = get_arg_val<uint32_t>(1), lists = get_arg_val<uint32_t>(2);
    const Cached cached;
    auto* go = at(scratch + GO + 16 * PART);
    do {
        invalidate_l1_cache();
    } while (*go == 0);
    const uint32_t n = *go - 1;
    *go = 0;
    if (n) {
        Params par;
        for (uint32_t i = 0; i < 8; i++) reinterpret_cast<uint32_t*>(&par)[i] = at(params)[i];
        weights(reinterpret_cast<const Cand*>(lists), n, par, reinterpret_cast<uint32_t*>(lists + LIST), PART, PARTS);
        *at(scratch + DONE + 16 * PART) = 1;
    }
}
