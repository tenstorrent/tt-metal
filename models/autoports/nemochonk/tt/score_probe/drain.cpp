// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "../dsa/prefill/common.hpp"

void kernel_main() {
    using namespace pf;
    constexpr uint32_t pages = get_compile_time_arg_val(11);
    const auto dst = get_noc_addr_from_bank_id<true>(0, get_arg_val<uint32_t>(0));
    for (uint32_t i = 0; i < pages; ++i) {
        cb_wait_front(LOGITS, 1);
        if (i + 4 >= pages) {
            noc_async_write(get_read_ptr(LOGITS), dst + (i % 4) * 4096, 4096);
            noc_async_write_barrier();
        }
        cb_pop_front(LOGITS, 1);
    }
}
