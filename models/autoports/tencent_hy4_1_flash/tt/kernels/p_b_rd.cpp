// Prefill, layer boundary: norms and F of this core's hidden tiles from DRAM; the root's constants.
#include "api/dataflow/dataflow_api.h"
#include "p_b.hpp"
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), base = get_common_arg_val<uint32_t>(1), first = get_common_arg_val<uint32_t>(2) * (HT + 1), k0 = get_arg_val<uint32_t>(0);
    constexpr uint32_t PAGE = 16384;
    auto at = [&](uint32_t page, uint32_t o) { return get_noc_addr_from_bank_id<true>(page & 7, base + (page >> 3) * PAGE + o); };
    for (uint32_t h = 0; h < BN; ++h) {
        noc_async_read(at(first + k0 + h, 0), B + B_WN + 2 * h * T32, 2 * T32);
        noc_async_read(at(first + k0 + h, 2 * T32), B + B_F + 4 * h * T16, 4 * T16);
    }
#ifdef ROOT
    noc_async_read(at(first + HT, 0), B + B_K, T32);
#endif
    noc_async_read_barrier();
    cb_reserve_back(H_PAR, 1);
    cb_push_back(H_PAR, 1);
}
