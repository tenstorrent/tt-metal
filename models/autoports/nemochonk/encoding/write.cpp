// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const auto dest = get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(2));
    cb_wait_front(16, 10);
    noc_async_write(get_read_ptr(16), dest + get_arg_val<uint32_t>(1) * 640, 640);
    noc_async_write_barrier();
    cb_pop_front(16, 10);
}
