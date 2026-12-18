// Probe: each core streams nbytes from one DRAM bank into an L1 ring (CH-byte reads, RING/CH in flight).
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t CH = get_compile_time_arg_val(0);
    constexpr uint32_t RING = get_compile_time_arg_val(1);
    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t base = get_arg_val<uint32_t>(1);
    const uint32_t nbytes = get_arg_val<uint32_t>(2);
    const uint32_t iters = get_arg_val<uint32_t>(3);
    const uint32_t l1 = get_write_ptr(0);
    if (nbytes == 0) {
        return;
    }
    uint64_t src = get_noc_addr_from_bank_id<true>(bank, base);
    for (uint32_t it = 0; it < iters; ++it) {
        uint32_t l1off = 0;
        for (uint32_t off = 0; off < nbytes; off += CH) {
            noc_async_read(src + off, l1 + l1off, CH);
            l1off += CH;
            if (l1off >= RING) {
                l1off = 0;
                noc_async_read_barrier();
            }
        }
        noc_async_read_barrier();
    }
}
