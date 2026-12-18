// SPDX-License-Identifier: Apache-2.0
// Each core owns three complete BF16 columns throughout the pipeline.
// The input and output groups read independent parts of the same bank.
#include "api/dataflow/dataflow_api.h"
#ifdef NEMO_DENSE_DUAL
#include "prompt_dense_pipeline_fetch.hpp"
#endif

void kernel_main() {
    constexpr uint32_t bytes = 96 * 2048, packet = 12288;
    const uint32_t bank = get_arg_val<uint32_t>(1), vc = get_arg_val<uint32_t>(2);
    const auto weights = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(0));
    noc_async_read_one_packet_set_state<true>(weights, packet, vc);
    cb_reserve_back(1, 288);
    const uint32_t base = get_write_ptr(1);
    for (uint32_t c = 0; c < 3; ++c) {
        const uint32_t src = get_arg_val<uint32_t>(3 + c);
        for (uint32_t off = 0; off < bytes; off += packet) {
            noc_async_read_one_packet_with_state<true, true>(
                static_cast<uint32_t>(weights) + src + off, base + c * bytes + off, vc);
        }
    }
    noc_async_read_barrier();
    cb_push_back(1, 288);
#ifdef NEMO_DENSE_DUAL
    constexpr uint32_t m = get_compile_time_arg_val(0);
    constexpr uint32_t chunk = get_compile_time_arg_val(1);
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    const bool down = get_arg_val<uint32_t>(6);
    const uint32_t index = get_arg_val<uint32_t>(7);
    constexpr uint32_t src = 8, sync = src + 32;
    const uint32_t activation = get_read_ptr(52);
    for (uint32_t start = 0; start < rows; start += 64) {
        await_panel(sync, 1 + start / 64);
        for (uint32_t i = 0; i < 2; i += m) {
            fetch_dense_input<m, chunk, src, true>(start / 32 + i, index, activation, down);
        }
    }
#endif
}
