// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "models/demos/blackhole/qwen38_flash_next/ttnn/fused/gr_fold/kernels/transport_phase.h"
#include "api/dataflow/endpoints.h"

void kernel_main() {
#ifdef INK_ROW_PRODUCER
    constexpr uint32_t stripes = 36, burst = 8;
#else
    constexpr uint32_t stripes = 48, burst = 8;
#endif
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
#ifndef INK_ROW_STREAM
    const uint32_t blocks = chunk << stage;
    // Exchange disjoint quarters, then the complete contiguous pairs.
    // The destination on every chip uses the origin's rank, not the
    // receiver's rank. Neither phase changes the local source slots.
    const uint32_t source = DataflowBuffer(20).get_read_ptr() + (rank >> stage) * blocks * 4096;
    const uint32_t destination = source;
#endif
    line.open<2>(stage, connection_arg);
    line.arrive(barrier_addr);
    auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_addr);
    noc_semaphore_wait_min(arrived, 1);
    noc_semaphore_set(arrived, 0);
#ifndef INK_ROW_STREAM
    Semaphore<>(stage).wait(stripes);
#endif
    DataflowBuffer staging(21 + stage);
    volatile PACKET_HEADER_TYPE* headers[burst];
    for (uint32_t j = 0; j < burst; ++j) {
        headers[j] = PacketHeaderPool::allocate_header();
    }
    // Every burst has one source fabric sender and one destination
    // worker. A flushed final packet covers all prior writes in order.
    auto packet =
        [&](unsigned j, unsigned count, unsigned src, unsigned dst, unsigned x, unsigned y, unsigned first = 0) {
#ifdef INK_ROW_ACK
            if (j + 1 < count) {
                fabric_multicast_noc_unicast_write(
                    &line.connection,
                    headers[first + j],
                    src,
                    4096,
                    tt::tt_fabric::NocUnicastCommandHeader{safe_get_noc_addr(x, y, dst, 0)},
                    1,
                    line.range);
                return;
            }
            const unsigned advance = count;
#else
            constexpr unsigned advance = 1;
#endif
            fabric_multicast_noc_fused_unicast_with_atomic_inc(
                &line.connection,
                headers[first + j],
                src,
                4096,
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    safe_get_noc_addr(x, y, dst, 0), safe_get_noc_addr(x, y, counter_addr, 0), advance, true},
                1,
                line.range);
        };
#ifdef INK_ROW_STREAM
    // The worker address is identical on each rank. Stage zero sends
    // only this rank's quarter. Stage one sends that same quarter over
    // the second edge and forwards the first edge's previous slot.
    const unsigned slots = chunk / 3;
#ifdef INK_ROW_PAIRS
    constexpr unsigned run = 2;
#else
    constexpr unsigned run = 1;
#endif
    static_assert(3 * run <= burst);
    auto send = [&](unsigned owner, unsigned part, unsigned begin = 0, unsigned end = 0) {
        if (!end) {
            end = stripes;
        }
        const auto offset = (owner * chunk + part * 3) * 4096;
        const auto addr = DataflowBuffer(20).get_read_ptr() + offset;
        auto fetch = [&](unsigned s) {
            for (unsigned k = 0; k < run; ++k) {
                const uint32_t xy = get_arg_val<uint32_t>(4 + s + k);
                noc.async_read(
                    UnicastEndpoint{},
                    staging,
                    3 * 4096,
                    {.noc_x = xy & 255, .noc_y = xy >> 8, .addr = addr},
                    {.offset_bytes = ((s / run & 1) * burst + 3 * k) * 4096});
            }
        };
        fetch(begin);
        for (unsigned s = begin; s < end; s += run) {
            noc.async_read_barrier();
            if (s + run < end) {
                fetch(s + run);
            }
            for (unsigned k = 0; k < run; ++k) {
                const uint32_t xy = get_arg_val<uint32_t>(4 + s + k);
                const uint32_t x = xy & 255, y = xy >> 8;
                for (unsigned j = 0; j < 3; ++j) {
                    packet(
                        j,
                        3,
                        staging.get_write_ptr() + ((s / run & 1) * burst + 3 * k + j) * 4096,
                        addr + j * 4096,
                        x,
                        y,
                        3 * k);
                }
            }
            noc.async_writes_flushed();
        }
    };
#ifdef INK_ROW_SQUARE
    // Send the rank-local block in both directions. Each transport
    // forwards only half of the opposite neighbor's previous block.
    for (unsigned n = 0; n <= slots; ++n) {
        Semaphore<>(n).wait(stripes);
        if (n) {
            send(rank ^ (stage ? 1 : 3), n - 1, stage * 24, stage * 24 + 24);
        }
        if (n < slots) {
            send(rank, n);
        }
    }
#else
    for (unsigned n = 0; n < slots + stage; ++n) {
#ifdef INK_ROW_PRODUCER
        Semaphore<>(n % 8).wait_min((n / 8 + 1) * stripes);
#else
        Semaphore<>(n).wait(stripes);
#endif
        if (n < slots) {
            send(rank, n);
        }
        if (stage && n) {
            send(rank ^ 1, n - 1);
        }
    }
#endif
#else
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
                packet(j, length(i), staging.get_write_ptr() + bank(i) + j * 4096, addr, x, y);
            }
            noc.async_writes_flushed();
        }
    }
#endif
    line.close();
    noc.async_full_barrier();
}
