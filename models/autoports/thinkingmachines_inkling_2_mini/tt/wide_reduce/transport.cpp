// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "models/demos/blackhole/qwen38_flash_next/ttnn/fused/gr_fold/kernels/transport_phase.h"
#include "api/dataflow/endpoints.h"

void kernel_main() {
    constexpr uint32_t stripes = 36, burst = 8;
    const uint32_t blocks = get_arg_val<uint32_t>(0);
    const uint32_t barrier_addr = get_arg_val<uint32_t>(1);
    const uint32_t counter_addr = get_arg_val<uint32_t>(2);
    size_t connection_arg = 3 + stripes;
    LineSender line;
    const Noc noc;
    Semaphore<> initialized(1);
    DataflowBuffer markers(3);
#if defined(COMPILE_FOR_BRISC)
    constexpr uint32_t stage = 0, src = 0, dst = 1;
#else
    constexpr uint32_t stage = 1, src = 16, dst = 2;
#ifdef INK_SUM_PROJECT
    // First 36 markers belong to stage one. The 36 stage-zero
    // markers at +1024 are initialized by the local workers before
    // they release semaphore zero. Never clear their live writes.
    noc.async_write_zeros(markers, 1024);
#else
    noc.async_write_zeros(markers, 4096);
#endif
    noc.write_zeros_l1_barrier();
    initialized.set(1);
#endif
    // The first peer cannot send until this device has cleared its array
    // of pair-ready flags, including if the opposite edge starts early.
    line.open<2>(stage, connection_arg);
    if constexpr (stage == 0) {
        initialized.wait(1);
    }
    line.arrive(barrier_addr);
    auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_addr);
    noc_semaphore_wait_min(arrived, 1);
    noc_semaphore_set(arrived, 0);
    if constexpr (stage == 0) {
        Semaphore<>(0).wait(stripes);
    }
    DataflowBuffer staging(5 + stage);
    const uint32_t source = DataflowBuffer(src).get_read_ptr();
    const uint32_t destination = DataflowBuffer(dst).get_write_ptr();
    volatile PACKET_HEADER_TYPE* headers[burst];
    for (uint32_t j = 0; j < burst; ++j) {
        headers[j] = PacketHeaderPool::allocate_header();
    }
    // Each burst has private headers. Reuse them only after all payload
    // and header reads have drained from this RISC's write queue.
#ifdef INK_SUM_GROUP
    // Visit every worker for a group of rows before advancing. Each
    // stripe remains contiguous in worker memory. Prefetch the next
    // packet batch, including across worker boundaries.
    for (uint32_t first = 0; first < blocks; first += INK_SUM_GROUP) {
        const uint32_t end = blocks - first < INK_SUM_GROUP ? blocks : first + INK_SUM_GROUP;
        auto length = [&](uint32_t i) { return end - i < burst ? end - i : burst; };
        auto fetch = [&](uint32_t s, uint32_t i, uint32_t bank) {
            const uint32_t xy = get_arg_val<uint32_t>(3 + s);
#ifdef INK_SUM_PROJECT
            if constexpr (stage == 0) {
                auto* published =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(markers.get_write_ptr() + 1024 + s * 16);
                noc_semaphore_wait_min(published, end);
            }
#endif
            if constexpr (stage == 1) {
                auto* marker = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(markers.get_write_ptr() + s * 16);
                noc_semaphore_wait_min(marker, end);
            }
            noc.async_read(
                UnicastEndpoint{},
                staging,
                length(i) * 4096,
                {.noc_x = xy & 255, .noc_y = xy >> 8, .addr = source + i * 4096},
                {.offset_bytes = bank});
        };
        uint32_t bank = 0;
        fetch(0, first, bank);
        for (uint32_t s = 0; s < stripes; ++s) {
            const uint32_t xy = get_arg_val<uint32_t>(3 + s);
            const uint32_t x = xy & 255, y = xy >> 8;
            for (uint32_t i = first; i < end; i += burst) {
                noc.async_read_barrier();
                const uint32_t next = bank ^ (burst * 4096);
                if (i + burst < end) {
                    fetch(s, i + burst, next);
                } else if (s + 1 < stripes) {
                    fetch(s + 1, first, next);
                }
                for (uint32_t j = 0; j < length(i); ++j) {
                    const uint32_t addr = destination + (i + j) * 4096;
                    const auto destination_noc = safe_get_noc_addr(x, y, addr, 0);
                    const auto payload = staging.get_write_ptr() + bank + j * 4096;
#ifdef INK_SUM_COALESCE
                    // This group traverses one channel in order. Only the
                    // final atomic needs to drain the remote writes. Its
                    // flushed increment covers even a short trailing group.
                    if (i + j + 1 < end) {
                        fabric_multicast_noc_unicast_write(
                            &line.connection,
                            headers[j],
                            payload,
                            4096,
                            tt::tt_fabric::NocUnicastCommandHeader{destination_noc},
                            1,
                            line.range);
                        continue;
                    }
                    const uint32_t advance = end - first;
#else
                    constexpr uint32_t advance = 1;
#endif
                    fabric_multicast_noc_fused_unicast_with_atomic_inc(
                        &line.connection,
                        headers[j],
                        payload,
                        4096,
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                            destination_noc, safe_get_noc_addr(x, y, counter_addr, 0), advance, true},
                        1,
                        line.range);
                }
                noc.async_writes_flushed();
                bank = next;
            }
        }
    }
#else
    for (uint32_t s = 0; s < stripes; ++s) {
        const uint32_t xy = get_arg_val<uint32_t>(3 + s);
        const uint32_t x = xy & 255, y = xy >> 8;
        if constexpr (stage == 1) {
            auto* marker = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(markers.get_write_ptr() + s * 16);
            noc_semaphore_wait_min(marker, 1);
        }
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
#endif
    line.close();
    noc.async_full_barrier();
}
