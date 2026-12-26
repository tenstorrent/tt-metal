// Prefill, engram layer: constants of this core's hidden tiles, the root's mask; the parts and post weights of the boundary that
// follows are cleared (it adds nothing).
#include "api/dataflow/dataflow_api.h"
#include "p_e.hpp"
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), base = get_common_arg_val<uint32_t>(1), first = get_common_arg_val<uint32_t>(2) * HT;
    const uint32_t v = get_common_arg_val<uint32_t>(3), mask = get_common_arg_val<uint32_t>(4);
    const uint32_t k0 = get_arg_val<uint32_t>(0), row = get_arg_val<uint32_t>(1);
    constexpr uint32_t PAGE = 16384;
    for (uint32_t h = 0; h < BN; ++h) {
        const uint32_t p = first + k0 + h;
        noc_async_read(get_noc_addr_from_bank_id<true>(p & 7, base + (p >> 3) * PAGE), B + E_C + 3 * h * T32, 3 * T32);
    }
#if defined(ROOT) && E_M1 == 5
    const uint32_t p = mask + row / 4;
    noc_async_read(get_noc_addr_from_bank_id<true>(p & 7, v + (p >> 3) * PAGE + row % 4 * T32), B + E_MASK, T32);
#endif
    noc_async_read_barrier();
    cb_reserve_back(H_PAR, 1);
    cb_push_back(H_PAR, 1);
#if E_M1 == 5
    for (uint32_t i = 0; i < 4 * BN * T16 / 4; ++i) W32(B + E_ZERO)[i] = 0;
    for (uint32_t i = 0; i < 2 * T32 / 4; ++i) W32(B + B_PP)[i] = 0;
#endif
}
