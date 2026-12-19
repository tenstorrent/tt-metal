// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const auto dst = get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1));
    // The last pack also guarantees the compute thread has consumed CB16.
    cb_wait_front(17, 2);
    cb_wait_front(16, 1);
    noc_async_write(get_read_ptr(16), dst, 2048);
    noc_async_write(get_read_ptr(17), dst + 2048, 8192);
    noc_async_write_barrier();
    cb_pop_front(16, 1);
    cb_pop_front(17, 2);
}
