// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t k = get_compile_time_arg_val(0);
    constexpr uint32_t mode = get_compile_time_arg_val(1);
    constexpr uint32_t total = mode ? 896 : 1088;
    const auto bank = get_arg_val<uint32_t>(0);
    const auto offset = get_arg_val<uint32_t>(1);
    const auto x = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(2));
    const auto w = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(3));
    cb_reserve_back(0, k);
    noc_async_read_one_packet(x, get_write_ptr(0), k * 64);
    noc_async_read_barrier();
    cb_push_back(0, k);
    cb_reserve_back(1, 10 * k);
    const uint32_t high = get_write_ptr(1);
    uint32_t low = 0;
    if constexpr (mode) {
        cb_reserve_back(2, 10 * k);
        low = get_write_ptr(2);
    }
    for (uint32_t e = 0; e < 10; ++e) {
        const uint64_t from = w + (e * 192 + offset) * total;
        if constexpr (mode) {
            for (uint32_t j = 0; j < k; j += 8) {
                noc_async_read_one_packet(from + j * 576, high + (e * k + j) * 576, 8 * 576);
            }
            for (uint32_t j = 0; j < k; j += 8) {
                noc_async_read_one_packet(from + k * 576 + j * 320, low + (e * k + j) * 320, 8 * 320);
            }
        } else {
            for (uint32_t j = 0; j < k; j += 8) {
                noc_async_read_one_packet(from + j * 1088, high + (e * k + j) * 1088, 8 * 1088);
            }
        }
        noc_async_read_barrier();
        cb_push_back(1, k);
        if constexpr (mode) {
            cb_push_back(2, k);
        }
    }
}
