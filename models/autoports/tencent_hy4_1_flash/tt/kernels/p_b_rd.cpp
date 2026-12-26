// Prefill, layer boundary: norms and F of this core's hidden tiles from DRAM; the root's constants. LOADED: the shuffle before has
// brought them (p_side.hpp).
#include "api/dataflow/dataflow_api.h"
#include "p_b.hpp"
void kernel_main() {
#ifndef LOADED
    const uint32_t B = get_common_arg_val<uint32_t>(0), base = get_common_arg_val<uint32_t>(1), first = get_common_arg_val<uint32_t>(2) * 32, k0 = get_arg_val<uint32_t>(0);
    constexpr uint32_t PAGE = 16384, PER = 3, SIZE = 5120;  // tt/prefill/constants.py
    auto at = [&](uint32_t page, uint32_t o) { return get_noc_addr_from_bank_id<true>(page & 7, base + (page >> 3) * PAGE + o); };
    for (uint32_t h = 0; h < BN; ++h) {
        const uint64_t from = at(first + (k0 + h) / PER, (k0 + h) % PER * SIZE);
        // the rest of these tiles is not looked at
        for (uint32_t f = 0; f < 2; ++f) noc_async_read(from + f * 512, B + B_WN + h * T32 + f * 1024, 512);
        for (uint32_t i = 0; i < 4; ++i)
            for (uint32_t f = 0; f < 2; ++f) noc_async_read(from + 1024 + (2 * i + f) * 512, B + B_F + (4 * h + i) * T16 + f * 1024, 512);
    }
#ifdef ROOT
    noc_async_read(at(first, PER * SIZE), B + B_K, 512);
#endif
    noc_async_read_barrier();
#endif
    cb_reserve_back(H_PAR, 1);
    cb_push_back(H_PAR, 1);
}
