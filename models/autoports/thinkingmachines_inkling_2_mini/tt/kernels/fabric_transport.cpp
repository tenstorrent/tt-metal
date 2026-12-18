// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Reuse the line sender's connection lifetime and barrier packet implementation.
#include "models/demos/blackhole/qwen38_flash_next/ttnn/fused/gr_fold/kernels/transport_phase.h"

#ifdef INK_TP_FANOUT
#include "../attention/multicast.hpp"
#endif

// CB5 is reserved exclusively on each link's transport core. Its four rank
// slices are the same across chips but can differ from the workers' CB maps.
// Local writers publish their own slot before incrementing the submit counter.
// Each ordered fabric stream writes the same slots on peer cores and
// acknowledges every packet. The next phase cannot overwrite data on another
// chip until every producer on that chip has consumed its previous result.
void kernel_main() {
    constexpr uint32_t workers = get_compile_time_arg_val(0);
    constexpr uint32_t stride = workers * get_compile_time_arg_val(1);
    constexpr uint32_t phases = get_compile_time_arg_val(2);
    constexpr uint32_t coordinates = 1 + phases * 3;
#ifdef INK_TP_BURST
    constexpr uint32_t packet = 4096, burst = 8;
#else
    constexpr uint32_t packet = 2048;
#endif
#ifdef INK_TP_FORWARD
    constexpr uint32_t half_packets = (stride / 2 + packet - 1) / packet;
    constexpr uint32_t first_count = 2 * half_packets;
    constexpr uint32_t last_count = 4 * half_packets;
#else
    constexpr uint32_t first_count = 2 * ((stride + packet - 1) / packet);
    constexpr uint32_t last_count = 2 * ((stride / 2 + packet - 1) / packet);
#endif
    const uint32_t rank = get_arg_val<uint32_t>(0);
#ifdef INK_TP_FANOUT
    size_t connection_arg = coordinates + 1 + get_arg_val<uint32_t>(coordinates);
#else
    size_t connection_arg = coordinates + workers * 2;
#endif
    LineSender line;
    // Each RISC sends over a single hop. The mesh descriptor selects
    // the physical direction, independently of the logical mesh rank.
#if defined(COMPILE_FOR_BRISC)
    line.open<2>(0, connection_arg);
#else
    line.open<2>(1, connection_arg);
#endif
    const Noc noc;
    Semaphore<> submit(3), handshake(4);
    const uint32_t scratch = DataflowBuffer(5).get_write_ptr();
#if defined(COMPILE_FOR_BRISC)
    // Publish the transport's base using semaphore 3 on each of its workers.
    handshake.set(scratch);
#ifdef INK_TP_FANOUT
    // No receiver shares the producer core. The first multicast fills
    // semaphore 3 before the link RISCs can use semaphore 4 to rendezvous.
    ink::attn::broadcast<true>(coordinates, get_semaphore(4), get_semaphore(3));
#ifdef INK_TP_PHASES
    const uint32_t complete = scratch + phases * 4 * stride;
#else
    const uint32_t complete = scratch + 4 * stride;
#endif
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(complete) = 1;
#if defined(INK_TP_EARLY) || defined(INK_TP_LATE)
    // The final release is immutable and distinct from the first. A
    // worker that arrives after both writes observes both completions.
    // Match the low address bits of the remote semaphore for both
    // NoC writes. The completion page is separate from the payload.
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(complete + 32) = 2;
#endif
#else
    for (uint32_t c = 0; c < workers; ++c) {
        handshake.relay_unicast(
            noc, submit, get_arg_val<uint32_t>(coordinates + c * 2), get_arg_val<uint32_t>(coordinates + c * 2 + 1));
    }
    noc.async_write_barrier();
#endif
    handshake.set(0);
#endif
#ifdef INK_TP_BURST
    volatile PACKET_HEADER_TYPE* headers[burst];
    for (unsigned j = 0; j < burst; ++j) {
        headers[j] = PacketHeaderPool::allocate_header();
    }
#endif
    for (uint32_t phase = 0; phase < phases; ++phase) {
        const uint32_t barrier_addr = get_arg_val<uint32_t>(1 + phase * 3);
        const uint32_t data_addr = get_arg_val<uint32_t>(2 + phase * 3);
        const uint32_t diagonal_addr = get_arg_val<uint32_t>(3 + phase * 3);
        // First rendezvous can overlap the producer's initial calculation.
        if (phase != 0) {
            submit.wait_min((phase + 1) * workers);
        }
#ifdef INK_TP_PHASES
        // Phase zero already established the peer's active program and
        // L1 map. Phase one can use its private offsets immediately.
        const uint32_t bank = scratch + phase * 4 * stride;
        if (!phase) {
            line.arrive(barrier_addr);
        }
#else
        const uint32_t bank = scratch;
        line.arrive(barrier_addr);
#endif
#if defined(COMPILE_FOR_BRISC)
#ifdef INK_TP_PHASES
        if (!phase)
#endif
        {
            auto* barrier = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_addr);
            noc_semaphore_wait_min(barrier, 2);
            noc_semaphore_set(barrier, 0);
        }
        if (phase == 0) {
            submit.wait_min(workers);
        }
        handshake.set(1);
#else
        handshake.wait(1);
#endif
        auto send = [&](uint32_t base, uint32_t count, uint32_t target) {
            for (uint32_t offset = 0; offset < count; offset += packet) {
                uint32_t addr = base + offset;
#ifdef INK_TP_BURST
                auto index = (offset / packet) % burst;
                if (!index && offset)
                    noc.async_writes_flushed();
                auto header = headers[index];
#else
                noc.async_writes_flushed();
                auto header = line.header;
#endif
#ifdef INK_TP_ACK
                // Each call follows one ordered channel to the same
                // destination. A strict final increment fences every
                // other write in the stream, including preceding bursts.
                if (offset + packet < count) {
                    fabric_multicast_noc_unicast_write(
                        &line.connection,
                        header,
                        addr,
                        packet,
                        tt::tt_fabric::NocUnicastCommandHeader{safe_get_noc_addr(my_x[0], my_y[0], addr, 0)},
                        1,
                        line.range);
                    continue;
                }
                const uint32_t advance = (count + packet - 1) / packet;
#else
                constexpr uint32_t advance = 1;
#endif
                fabric_multicast_noc_fused_unicast_with_atomic_inc(
                    &line.connection,
                    header,
                    addr,
                    (count - offset < packet ? count - offset : packet),
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                        safe_get_noc_addr(my_x[0], my_y[0], addr, 0),
                        safe_get_noc_addr(my_x[0], my_y[0], target, 0),
                        advance,
                        true},
                    1,
                    line.range);
            }
            noc.async_writes_flushed();
        };
        // Send our slice to both neighbours in parallel. Forward disjoint
        // halves of the other neighbour's slice, completing the diagonal.
#ifdef INK_TP_FORWARD
        // The receiver on edge 1 forwards the top half via its NCRISC
        // and that on edge 3 the bottom half via its BRISC. Only these
        // two halves need to arrive before either relay can start.
#if defined(COMPILE_FOR_BRISC)
        constexpr uint32_t priority = stride / 2;
#else
        constexpr uint32_t priority = 0;
#endif
        send(bank + rank * stride + priority, stride / 2, data_addr);
        // The other halves and both diagonal copies share the final
        // barrier. A late packet cannot leak into the next phase.
        send(bank + rank * stride + stride / 2 - priority, stride / 2, diagonal_addr);
#else
        send(bank + rank * stride, stride, data_addr);
#endif
#if defined(COMPILE_FOR_BRISC)
        auto* data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(data_addr);
        noc_semaphore_wait_min(data, first_count);
        noc_semaphore_set(data, 0);
        handshake.wait(2);
        handshake.set(3);
#ifdef INK_TP_EARLY
        ink::attn::broadcast<true>(coordinates, complete, get_semaphore(4));
#endif
        send(bank + (rank ^ 3) * stride, stride / 2, diagonal_addr);
#ifdef INK_TP_LATE
        ink::attn::broadcast<true>(coordinates, complete, get_semaphore(4));
#endif
        auto* diagonal = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(diagonal_addr);
        noc_semaphore_wait_min(diagonal, last_count);
        noc_semaphore_set(diagonal, 0);
        handshake.wait(4);
        handshake.set(0);
#if defined(INK_TP_EARLY) || defined(INK_TP_LATE)
        ink::attn::broadcast<true>(coordinates, complete + 32, get_semaphore(4));
#elif defined(INK_TP_FANOUT)
        ink::attn::broadcast<true>(coordinates, complete, get_semaphore(4));
#else
        for (uint32_t c = 0; c < workers; ++c) {
            handshake.up(
                noc, get_arg_val<uint32_t>(coordinates + c * 2), get_arg_val<uint32_t>(coordinates + c * 2 + 1), 1);
        }
        noc.async_atomic_barrier();
#endif
#else
        handshake.set(2);
        handshake.wait(3);
        send(bank + (rank ^ 1) * stride + stride / 2, stride / 2, diagonal_addr);
        handshake.set(4);
#endif
    }
#if defined(COMPILE_FOR_BRISC)
    submit.set(0);
#endif
    line.close();
    noc.async_full_barrier();
}
