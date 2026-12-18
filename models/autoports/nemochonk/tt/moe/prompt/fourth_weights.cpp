// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "fourth.hpp"

// Independent of the shared tiler on the other RISC. Join the planner
// barrier immediately, so plan distribution overlaps the last W1 panels.
void kernel_main() {
    const auto bank = get_arg_val<uint32_t>(0);
    const auto xy = get_arg_val<uint32_t>(1);
    auto planner = [xy](uint32_t ptr) { return get_noc_addr(xy >> 16, xy & 65535, ptr); };
    for (uint32_t i = 0; i < 8; ++i) {
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(24) + 16 * i), 0);
    }
    noc_semaphore_inc(planner(get_semaphore(5)), 1);
    noc_async_atomic_barrier();
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
    const auto plan = get_write_ptr(20);
    noc_async_read(planner(plan), plan, fourth::plan_bytes);
    noc_async_read_barrier();
    invalidate_l1_cache();
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 1);
    auto records = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(plan);
    const uint32_t groups = fourth::size(3, records[0]);
    static_assert(noc_mode == DM_DEDICATED_NOC);
    const auto incoming = NOC_CMD_BUF_READ_REG(noc_index, read_cmd_buf, NOC_CTRL);
    noc_async_read_one_packet_set_state<true>(get_noc_addr_from_bank_id<true>(bank, 0), 8 * 576, 1);
    for (uint32_t g = 0; g < groups; ++g) {
        const uint32_t id = records[fourth::stride * (1 + fourth::index(3, g))];
        const auto src =
            get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(2 + id / 64)) + (id % 64) * 96 * 896;
        cb_reserve_back(1, 96);
        cb_reserve_back(2, 96);
        for (uint32_t t = 0; t < 96; t += 8) {
            noc_async_read_one_packet(src + t * 576, get_write_ptr(1) + t * 576, 8 * 576);
        }
        for (uint32_t t = 0; t < 96; t += 8) {
            noc_async_read_one_packet(src + 96 * 576 + t * 320, get_write_ptr(2) + t * 320, 8 * 320);
        }
        noc_async_read_barrier();
        cb_push_back(1, 96);
        cb_push_back(2, 96);
    }
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CTRL, incoming);
}
