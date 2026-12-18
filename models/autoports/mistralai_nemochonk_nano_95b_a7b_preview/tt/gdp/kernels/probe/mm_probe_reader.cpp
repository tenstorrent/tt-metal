// Fills the probe's operand CBs with zeros once (values do not change matmul timing). Runtime args: a tiles, b tiles,
// tile bytes.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t na = get_arg_val<uint32_t>(0), nb = get_arg_val<uint32_t>(1), tb = get_arg_val<uint32_t>(2);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t cb = 0; cb < 2; ++cb) {
        const uint32_t n = cb == 0 ? na : nb;
        cb_reserve_back(cb, n);
        const uint32_t base = get_write_ptr(cb);
        for (uint32_t off = 0; off < n * tb; off += MEM_ZEROS_SIZE) {
            noc_async_read(z, base + off, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        cb_push_back(cb, n);
    }
}
