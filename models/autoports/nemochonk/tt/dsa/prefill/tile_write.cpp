// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "../../gdp/markers.hpp"

void kernel_main() {
    Markers stamps;
    stamps.mark(0);
#ifdef DSA_STREAM_UP
    // Make the first K slice of every column available together. The
    // activation mover runs independently. Once all weights are resident
    // this mover drains the same BF16 output slots as the original writer.
    const auto base = get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(2));
    const auto weights = static_cast<uint32_t>(base) + get_arg_val<uint32_t>(4);
    constexpr uint32_t packet = 12288;
    noc_async_read_one_packet_set_state<true>(base, packet, get_arg_val<uint32_t>(5));
    for (uint32_t k = 0; k < 96; k += 12) {
        cb_reserve_back(1, 36);
        const auto target = get_write_ptr(1);
        for (uint32_t c = 0; c < 3; ++c) {
            const uint32_t src = weights + (c * 96 + k) * 2048;
            noc_async_read_one_packet_with_state(src, target + c * 12 * 2048);
            noc_async_read_one_packet_with_state(src + packet, target + c * 12 * 2048 + packet);
        }
        noc_async_read_barrier();
        cb_push_back(1, 36);
    }
#endif
    stamps.mark(1);
    const auto dst = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(0), 4608);
    const auto off = get_arg_val<uint32_t>(1) * 192;
    for (uint32_t p = 0; p < 6; ++p) {
        cb_wait_front(16, 6);
        stamps.mark(2 + p);
        for (uint32_t i = 0; i < 64; ++i) {
            noc_async_write(get_read_ptr(16) + i * 192, dst.get_noc_addr(64 * p + i) + off, 192);
        }
        noc_async_write_barrier();
        cb_pop_front(16, 6);
    }
    stamps.mark(8);
    stamps.write(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(1));
}
