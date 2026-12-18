// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "models/demos/blackhole/qwen38_flash_next/ttnn/fused/gr_fold/kernels/transport_phase.h"
#include "api/dataflow/endpoints.h"

void kernel_main() {
    constexpr uint32_t stripes = 48, burst = 8;
    const uint32_t chunk = get_arg_val<uint32_t>(0);
    const uint32_t barrier_addr = get_arg_val<uint32_t>(1);
    const uint32_t counter_addr = get_arg_val<uint32_t>(2);
    const uint32_t rank = get_arg_val<uint32_t>(3);
    size_t connection_arg = 4 + stripes;
    LineSender line;
    const Noc noc;
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t stage = 0;
#else
    constexpr uint32_t stage = 1;
#endif
    const uint32_t blocks = chunk << stage;
    // Exchange disjoint quarters, then the complete contiguous pairs.
    // The destination on every chip uses the origin's rank, not the
    // receiver's rank. Neither phase changes the local source slots.
    const uint32_t source = DataflowBuffer(20).get_read_ptr() + (rank >> stage) * blocks * 4096;
    const uint32_t destination = source;
    line.open<2>(stage, connection_arg);
    line.arrive(barrier_addr);
    auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_addr);
    noc_semaphore_wait_min(arrived, 1);
    noc_semaphore_set(arrived, 0);
    Semaphore<>(stage).wait(stripes);
    DataflowBuffer staging(21 + stage);
    volatile PACKET_HEADER_TYPE* headers[burst];
    for (uint32_t j = 0; j < burst; ++j) {
        headers[j] = PacketHeaderPool::allocate_header();
    }
    for (uint32_t s = 0; s < stripes; ++s) {
        const uint32_t xy = get_arg_val<uint32_t>(4 + s);
        const uint32_t x = xy & 255, y = xy >> 8;
        auto bank = [](uint32_t i) { return (i & burst) * 4096; };
        auto length = [&](uint32_t i) { return blocks - i < burst ? blocks - i : burst; };
        auto fetch = [&](uint32_t i) {
            noc.async_read(
                UnicastEndpoint{},
                staging,
                length(i) * 4096,
                {.noc_x = x, .noc_y = y, .addr = source + i * 4096},
                {.offset_bytes = bank(i)});
        };
        fetch(0);
        for (uint32_t i = 0; i < blocks; i += burst) {
            noc.async_read_barrier();
            if (i + burst < blocks) {
                fetch(i + burst);
            }
            for (uint32_t j = 0; j < length(i); ++j) {
                const uint32_t addr = destination + (i + j) * 4096;
                fabric_multicast_noc_fused_unicast_with_atomic_inc(
                    &line.connection,
                    headers[j],
                    staging.get_write_ptr() + bank(i) + j * 4096,
                    4096,
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                        safe_get_noc_addr(x, y, addr, 0), safe_get_noc_addr(x, y, counter_addr, 0), 1, true},
                    1,
                    line.range);
            }
            noc.async_writes_flushed();
        }
    }
    line.close();
    noc.async_full_barrier();
}
