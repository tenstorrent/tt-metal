// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "../dsa/prefill/common.hpp"

void kernel_main() {
    using namespace pf;
    constexpr uint32_t pages = get_compile_time_arg_val(11);
    static_assert(pages >= 4 && pages % 4 == 0);
    // Q, blend coefficients and a full ring of K. Read only at startup.
    const auto src = get_noc_addr_from_bank_id<true>(0, get_arg_val<uint32_t>(0));
    cb_reserve_back(IQ_RM, 4);
    cb_reserve_back(WEIGHTS, 1);
    cb_reserve_back(IK_RM, 16);
    noc_async_read(src, get_write_ptr(IQ_RM), 8192);
    noc_async_read(src + 8192, get_write_ptr(WEIGHTS), 2048);
    noc_async_read(src + 10240, get_write_ptr(IK_RM), 32768);
    noc_async_read_barrier();
    cb_push_back(IQ_RM, 4);
    cb_push_back(WEIGHTS, 1);
    cb_push_back(IK_RM, 16);
    for (uint32_t i = 0; i < pages; ++i) {
        // Release one input slot per consumed output. Four slots
        // suffice for double buffering adjacent pairs of keys.
        cb_wait_front(SECOND_LOGITS, 1);
        cb_pop_front(SECOND_LOGITS, 1);
        if (i + 4 < pages) {
            cb_reserve_back(IK_RM, 4);
            cb_push_back(IK_RM, 4);
        }
    }
}
