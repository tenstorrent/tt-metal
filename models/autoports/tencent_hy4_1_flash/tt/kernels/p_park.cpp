// Prefill, chunks whose MLP needs all of L1: this core's residual and post weights to DRAM (PARK) or back. One page of 16 KB at a time.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), base = get_common_arg_val<uint32_t>(1), me = get_arg_val<uint32_t>(0);
    constexpr uint32_t PAGE = 16384;
    for (uint32_t i = 0; i < PK_PAGES; ++i) {
        const uint32_t p = me * PK_PAGES + i, a = B + PK_AT + i * PAGE, n = i + 1 < PK_PAGES ? PAGE : PK_BYTES - i * PAGE;
        const uint64_t d = get_noc_addr_from_bank_id<true>(p & 7, base + (p >> 3) * PAGE);
#ifdef PARK
        noc_async_write(a, d, n);
#else
        noc_async_read(d, a, n);
#endif
    }
#ifdef PARK
    noc_async_write_barrier();
#else
    noc_async_read_barrier();
#endif
}
