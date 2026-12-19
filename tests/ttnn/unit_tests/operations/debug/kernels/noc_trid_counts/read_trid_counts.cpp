// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Write the outstanding-request count of every transaction ID on both NOCs to DRAM page 0
// (word noc * 16 + id), as this kernel finds them at entry.

#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t NUM_IDS = NOC_MAX_TRANSACTION_ID + 1;
    constexpr uint32_t PAGE_BYTES = 2048;
    const uint32_t buffer_addr = get_arg_val<uint32_t>(0);
    constexpr auto args = TensorAccessorArgs<0>();
    const auto buffer = TensorAccessor(args, buffer_addr, PAGE_BYTES);

    const uint32_t scratch = get_write_ptr(tt::CBIndex::c_0);
    volatile tt_l1_ptr uint32_t* result = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    for (uint32_t noc = 0; noc < NUM_NOCS; noc++) {
        for (uint32_t id = 0; id < NUM_IDS; id++) {
            result[noc * NUM_IDS + id] = NOC_STATUS_READ_REG(noc, NIU_MST_REQS_OUTSTANDING_ID(id));
        }
    }
    {
        // complete the stores before the NOC reads them
        uint32_t sink;
        asm volatile("lw %0, 0(%1)\n\tand x0, x0, %0" : "=&r"(sink) : "r"(result) : "memory");
    }
    noc_async_write(scratch, buffer.get_noc_addr(0), NUM_NOCS * NUM_IDS * sizeof(uint32_t));
    noc_async_write_barrier();
}
