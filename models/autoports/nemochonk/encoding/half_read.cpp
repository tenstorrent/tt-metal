// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    auto src = get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1));
    for (uint32_t c = 0; c < 4; ++c) {
        cb_reserve_back(c, 1);
        noc_async_read(src + 2048 * c, get_write_ptr(c), 2048);
    }
    noc_async_read_barrier();
    for (uint32_t c = 0; c < 4; ++c) {
        cb_push_back(c, 1);
    }
}
