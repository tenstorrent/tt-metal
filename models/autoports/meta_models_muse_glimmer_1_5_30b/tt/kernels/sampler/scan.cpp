// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Logits core, all five RISCs: the maximum of every tile row of its logits; the BRISC sends each row's to its owner.
#ifdef COMPILE_FOR_TRISC
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#else
#include "api/dataflow/dataflow_api.h"
#endif
#include "common.hpp"

void kernel_main() {
    using namespace sampler;
    const uint32_t scratch = get_arg_val<uint32_t>(0), logits = get_arg_val<uint32_t>(1), tiles = get_arg_val<uint32_t>(2);
    const uint32_t rows = get_arg_val<uint32_t>(3), face = get_arg_val<uint32_t>(4);
    constexpr uint32_t PARTS = 5;
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t part = 0;
#elif defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t part = 1;
#else
    constexpr uint32_t part = 2 + COMPILE_FOR_TRISC;
#endif
    invalidate_l1_cache();
    scan(logits, tiles, rows, face, scratch + DATA, part, PARTS);
#ifndef COMPILE_FOR_BRISC
    *at(scratch + DONE + 16 * part) = 1;
#else
    const uint32_t to = get_arg_val<uint32_t>(5);  // this core's place in the owners' scratch
    const uint32_t owner = get_arg_val<uint32_t>(6);  // the owners' scratch
    for (uint32_t i = 1; i < PARTS; i++) {
        auto* done = at(scratch + DONE + 16 * i);
        do {
            invalidate_l1_cache();
        } while (*done == 0);
        *done = 0;
    }
    for (uint32_t r = 0; r < rows; r++) {
        const uint32_t x = get_arg_val<uint32_t>(7 + 2 * r), y = get_arg_val<uint32_t>(8 + 2 * r);
        noc_async_write(scratch + DATA + MAXIMA * r, get_noc_addr(x, y, to), (4 * tiles + 15) & ~15u);
    }
    noc_async_writes_flushed();  // an increment leaves by another command buffer and would overtake a write
    for (uint32_t r = 0; r < rows; r++) {
        noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(7 + 2 * r), get_arg_val<uint32_t>(8 + 2 * r), owner + ARRIVED), 1);
    }
    noc_async_full_barrier();
#endif
}
