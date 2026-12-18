// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Reuse the line sender's connection lifetime and barrier packet implementation.
#include "models/demos/blackhole/qwen38_flash_next/ttnn/fused/gr_fold/kernels/transport_phase.h"

// CB5 is reserved exclusively on each link's transport core. Its four rank
// slices are the same across chips but can differ from the workers' CB maps.
// Local writers publish their own slot before incrementing the submit counter.
// Each fabric packet writes the same slot on peer cores and raises their data
// counters. A phase cannot start overwriting the previous phase on another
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
    constexpr uint32_t packets = (stride + packet - 1) / packet;
    const uint32_t rank = get_arg_val<uint32_t>(0);
    size_t connection_arg = coordinates + workers * 2;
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
    for (uint32_t c = 0; c < workers; ++c) {
        handshake.relay_unicast(
            noc, submit, get_arg_val<uint32_t>(coordinates + c * 2), get_arg_val<uint32_t>(coordinates + c * 2 + 1));
    }
    noc.async_write_barrier();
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
                fabric_multicast_noc_fused_unicast_with_atomic_inc(
                    &line.connection,
                    header,
                    addr,
                    (count - offset < packet ? count - offset : packet),
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                        safe_get_noc_addr(my_x[0], my_y[0], addr, 0),
                        safe_get_noc_addr(my_x[0], my_y[0], target, 0),
                        1,
                        true},
                    1,
                    line.range);
            }
            noc.async_writes_flushed();
        };
        // Send our slice to both neighbours in parallel. Forward disjoint
        // halves of the other neighbour's slice, completing the diagonal.
        send(bank + rank * stride, stride, data_addr);
#if defined(COMPILE_FOR_BRISC)
        auto* data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(data_addr);
        noc_semaphore_wait_min(data, 2 * packets);
        noc_semaphore_set(data, 0);
        handshake.wait(2);
        handshake.set(3);
        send(bank + (rank ^ 3) * stride, stride / 2, diagonal_addr);
        auto* diagonal = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(diagonal_addr);
        noc_semaphore_wait_min(diagonal, 2 * ((stride / 2 + packet - 1) / packet));
        noc_semaphore_set(diagonal, 0);
        handshake.wait(4);
        handshake.set(0);
        for (uint32_t c = 0; c < workers; ++c) {
            handshake.up(
                noc, get_arg_val<uint32_t>(coordinates + c * 2), get_arg_val<uint32_t>(coordinates + c * 2 + 1), 1);
        }
        noc.async_atomic_barrier();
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
