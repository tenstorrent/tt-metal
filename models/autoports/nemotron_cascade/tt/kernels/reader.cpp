// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

inline void fetch(uint32_t cb, uint32_t addr, uint32_t tile, uint32_t n, uint32_t stride = 1) {
    const InterleavedAddrGen<true> src = {.bank_base_address = addr, .page_size = 2048};
    cb_reserve_back(cb, n);
    const auto base = get_write_ptr(cb);
    for (uint32_t i = 0; i < n; i++) {
        noc_async_read_page(tile + i * stride, src, base + i * 2048);
    }
    noc_async_read_barrier();
    cb_push_back(cb, n);
}

#ifdef MAMBA
#include "mamba_reader.hpp"
#elif defined(ATTENTION)
#include "attention_reader.hpp"
#endif

#ifdef MOE
#include "moe_reader.hpp"
#endif

void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    if (core < 12) {
        fetch(0, get_arg_val<uint32_t>(1), 7 * core, 7);
        fetch(1, get_arg_val<uint32_t>(2), 7 * core, 7);
    }
    if (core < WIDTH) {
        for (uint32_t k = 0; k < 84; k += 4) {
            fetch(3, get_arg_val<uint32_t>(3), k * WIDTH + core, 4, WIDTH);
        }
    }
#if defined(MOE)
    experts(core);
#elif !defined(PROJECTION_ONLY)
    mixer(core);
    if (core < 84) {
        for (uint32_t k = 0; k < 32; k += 4) {
            fetch(3, get_arg_val<uint32_t>(4), k * 84 + core, 4, 84);
        }
    }
#endif
}
