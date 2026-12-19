// SPDX-License-Identifier: Apache-2.0
// One copy of each routed row per lane. Its 768 elements occupy one
// packet in DRAM. Tile the full row before splitting it into 8 stripes.
#include "api/dataflow/dataflow_api.h"
#include "lane_tiler.hpp"
#include "lane_reuse.hpp"

void kernel_main() {
    static_assert(get_compile_time_arg_val(0) == 4096 && lane_reuse::slots == 592);
    static_assert(MOE_GROUP == 32 && NEMO_LANE_REUSE == 96 && NEMO_PREFER_LANE == 4);
    constexpr uint32_t burst = get_compile_time_arg_val(1);
    static_assert(burst == 1 || burst == 2);
    constexpr uint32_t bytes = 2 * lane_plan::words;
    static_assert(bytes == 40384);
    const uint32_t lane = get_arg_val<uint32_t>(0), planner = get_arg_val<uint32_t>(1);
    const auto latent = TensorAccessor(TensorAccessorArgs<2>(), get_arg_val<uint32_t>(2), 1536);
    auto address = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(lane_tiler::records));
    noc_semaphore_wait_min(address, 1);
    const uint32_t list = get_write_ptr(20);
    noc_async_read(get_noc_addr(planner >> 16, planner & 65535, *address + lane * bytes), list, bytes);
    noc_async_read_barrier();
    invalidate_l1_cache();
    auto records = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(list);
    auto order = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(31));
    const auto n = records[0];
    lane_reuse::plan<NEMO_LANE_REUSE>(lane, n, records, order);
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(lane_tiler::length)), n + 1);

    // Each pair starts in slot zero or two of a four-slot ring. The
    // final unpaired group needs only one slot. No packet crosses a wrap.
    for (uint32_t start = 0; start < n; start += burst) {
        const uint32_t count = start + burst <= n ? burst : 1;
        cb_reserve_back(25, count * 24);
        const auto base = get_write_ptr(25);
        for (uint32_t i = 0; i < count; ++i) {
            const auto group = records + order[start + i];
            const uint32_t dst = base + i * 49152;
            const uint32_t valid = group[1];
            for (uint32_t row = 0; row < valid; ++row) {
                const uint32_t src = group[2 + row] / 10;
                noc_async_read_one_packet(latent.get_noc_addr(src), dst + row * 1536, 1536);
            }
        }
        noc_async_read_barrier();
        cb_push_back(25, count * 24);
    }
}
