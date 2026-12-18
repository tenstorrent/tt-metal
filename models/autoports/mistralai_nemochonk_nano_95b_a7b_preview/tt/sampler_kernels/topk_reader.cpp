// SPDX-License-Identifier: Apache-2.0
// Per-chip top-32 (sampler_fast.LocalTopK), reader (NCRISC): this core's n logits tiles [t0, t0 + n) into CB 0 in
// groups of 8, and an all-ones bf16 scaler tile (reduce MAX) into CB 1.
// Common args: logits address, n. Per-core args: t0.
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t logits_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t n = get_common_arg_val<uint32_t>(1);
    const uint32_t t0 = get_arg_val<uint32_t>(0);
    constexpr uint32_t CB_IN = 0, CB_S = 1, TILE = 2048;

    cb_reserve_back(CB_S, 1);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_S));
    for (uint32_t i = 0; i < TILE / 4; ++i) {
        s[i] = 0x3F803F80u;
    }
    cb_push_back(CB_S, 1);

    const InterleavedAddrGen<true> g = {.bank_base_address = logits_addr, .page_size = TILE};
    DeviceZoneScopedN("TK-READ");
    for (uint32_t b = 0; b < n; b += 8) {
        cb_reserve_back(CB_IN, 8);
        const uint32_t l1 = get_write_ptr(CB_IN);
        for (uint32_t j = 0; j < 8; ++j) {
            noc_async_read(g.get_noc_addr(t0 + b + j), l1 + j * TILE, TILE);
        }
        noc_async_read_barrier();
        cb_push_back(CB_IN, 8);
    }
}
