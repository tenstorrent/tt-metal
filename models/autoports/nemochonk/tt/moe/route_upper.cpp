// SPDX-License-Identifier: Apache-2.0
// The existing router RISC publishes the 512 adjusted or raw scores.
// Its companion here ranks IDs 256..511 using the same fixed point keys.
#include "api/dataflow/dataflow_api.h"
#include "schedule.hpp"
#include "topk.hpp"
void kernel_main() {
    cb_wait_front(15, 1);
    cb_reserve_back(16, 1);
    BestTen list;
    auto keys = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_write_ptr(16));
    auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(16) + 64);
    scan_half<gate_reduce, 256>(get_read_ptr(14), list);
    for (uint32_t i = 0; i < 10; ++i) {
        keys[i] = list.best[i];
        ids[i] = list.top[i];
    }
    asm volatile("fence" ::: "memory");
    cb_push_back(16, 1);
    cb_pop_front(15, 1);
}
