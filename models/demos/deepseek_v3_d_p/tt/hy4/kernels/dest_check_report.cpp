// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The fabric destination check's records (ttnn/cpp/ttnn/operations/ccl/common/kernels/hy4_fabric_dest_check.hpp) of
// this core, both data-movement processors, copied from the mailbox to the core's page of a DRAM tensor
// [cores, 32] uint32 (row-major, interleaved: page p is in bank p % 8 at (p / 8) * page), then optionally cleared.
// Words 0 .. 23: the two records as they are; 24: the records' L1 address; 25: the mailbox's
// core_info.l1_unreserved_start; 26: the reserved map's end; 27: 0x4859 << 16 | y << 8 | x (this core, NoC 0).
//
// compile-time args: [cb, page bytes, clear];  runtime arg (per core): [page];  common runtime args: [out address]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/dev_msgs.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t page = get_compile_time_arg_val(1);
    constexpr uint32_t clear = get_compile_time_arg_val(2);
    constexpr uint32_t WORDS = 24;
    constexpr uint32_t BANKS = 8;
    static_assert(page % 64 == 0 && page >= (WORDS + 8) * 4 && WORDS * 4 <= debug_ring_buf_size);

    const uint32_t p = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    volatile tt_l1_ptr uint32_t* box =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(GET_MAILBOX_ADDRESS_DEV(watcher.debug_ring_buf));
    const uint32_t l1 = (get_write_ptr(cb) + 63) & ~63u;
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);

    invalidate_l1_cache();  // (the other processor's record)
    for (uint32_t w = 0; w < WORDS; ++w) {
        out[w] = box[w];
    }
    out[24] = reinterpret_cast<uint32_t>(box);
    out[25] = *GET_MAILBOX_ADDRESS_DEV(core_info.l1_unreserved_start);
    out[26] = MEM_MAP_END;
    out[27] = (0x4859u << 16) | (static_cast<uint32_t>(my_y[0]) << 8) | static_cast<uint32_t>(my_x[0]);
    for (uint32_t w = 28; w < page / 4; ++w) {
        out[w] = 0;
    }
    noc_async_write(l1, get_noc_addr_from_bank_id<true>(p % BANKS, out_addr + (p / BANKS) * page), page);
    noc_async_write_barrier();
    if (clear) {
        for (uint32_t w = 0; w < WORDS; ++w) {
            box[w] = 0;
        }
    }
}
