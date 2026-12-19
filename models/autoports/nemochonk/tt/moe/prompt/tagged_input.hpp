// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace tagged_input {
// Each projection worker consumes a whole 32-row block before it
// produces the output that lets this RISC advance to the next one.
// One turn of CB27 holds exactly four 24-tile matmul inputs.
template <typename Source>
inline void collect(uint32_t index, Source source) {
    static_assert(noc_mode == DM_DEDICATED_NOC);
    constexpr uint32_t width = 24, peers = 4, bytes = 6 * 2048;
    cb_reserve_back(27, 4 * width);
    const auto dst = get_write_ptr(27);
    for (uint32_t part = 0; part < 4; ++part) {
        noc_async_read_set_trid(part + 1);
        for (uint32_t t = 0; t < peers; ++t) {
            const uint32_t lane = part * peers + (t + index) % peers;
            noc_async_read_one_packet(source(lane), dst + lane * bytes, bytes);
        }
    }
    // Publish the original K order, independent of response order.
    // Restore the default read ID and drain the final piece before
    // any acknowledgement can release a tiler's input slot.
    for (uint32_t tag = 1; tag <= 3; ++tag) {
        noc_async_read_barrier_with_trid(tag);
        cb_push_back(27, width);
    }
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    cb_push_back(27, width);
}
}  // namespace tagged_input
