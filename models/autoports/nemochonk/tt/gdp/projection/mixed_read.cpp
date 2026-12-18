// SPDX-License-Identifier: Apache-2.0
// GDP uses separate banks of BFP8_B up weights and BF16 down weights.
// Each reader owns consecutive columns in one DRAM bank. A 12-tile BFP8_B
// packet fits under Blackhole's 16384-byte NoC burst limit.
#include "api/dataflow/dataflow_api.h"

template <bool protect>
void stream() {
    constexpr uint32_t up_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t down_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t chunk = get_compile_time_arg_val(2);
    constexpr uint32_t depth = protect ? 4 : get_compile_time_arg_val(3);
    constexpr uint32_t panels = get_compile_time_arg_val(4);
    constexpr uint32_t cb = protect ? 19 : 1;
    constexpr uint32_t bytes = chunk * (protect ? 2048 : 1088);
    constexpr uint32_t packet = protect ? bytes / 2 : bytes;
    static_assert(packet <= 16384 && up_tiles % chunk == 0 && down_tiles % chunk == 0);
    const uint32_t bank = get_arg_val<uint32_t>(1), vc = get_arg_val<uint32_t>(2), slot = get_arg_val<uint32_t>(3);
    const auto up = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(0));
    const auto down = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(4));
    const uint32_t base = get_write_ptr(cb);
    // Match stream_linear_reader: keep a second tagged request outstanding
    // while retiring the first. The stream spans every prompt panel.
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_one_packet_set_state<true>(up, packet, vc);
    uint32_t next = 1, previous = 0;
    for (uint32_t panel = 0; panel < panels; ++panel) {
        for (uint32_t tile = 0; tile < up_tiles; tile += chunk) {
            cb_reserve_back(cb, previous ? 2 * chunk : chunk);
            noc_async_read_set_trid(next);
            uint32_t src = (slot * up_tiles + tile) * (protect ? 2048 : 1088);
            for (uint32_t off = 0; off < bytes; off += packet) {
                noc_async_read_one_packet_with_state_with_trid(up, src + off, base + (next - 1) * bytes + off, next);
            }
            if (previous) {
                noc_async_read_barrier_with_trid(previous);
                cb_push_back(cb, chunk);
            }
            previous = next;
            next = next == depth ? 1 : next + 1;
        }
    }
    noc_async_read_barrier_with_trid(previous);
    cb_push_back(cb, chunk);
    noc_async_read_set_trid(0);
    // The whole down matrix fits in a single 72 KiB CB. Republish it for
    // every output panel without rereading DRAM.
    cb_reserve_back(19, down_tiles);
    noc_async_read(down + get_arg_val<uint32_t>(5) * down_tiles * 2048, get_write_ptr(19), down_tiles * 2048);
    noc_async_read_barrier();
    cb_push_back(19, down_tiles);
#ifndef NEMO_PROTECT_V
    for (uint32_t panel = 1; panel < panels; ++panel) {
        cb_reserve_back(19, down_tiles);
        cb_push_back(19, down_tiles);
    }
#endif
}

void kernel_main() {
#ifdef NEMO_PROTECT_V
    if (get_arg_val<uint32_t>(6)) {
        stream<true>();
        return;
    }
#endif
    stream<false>();
}
