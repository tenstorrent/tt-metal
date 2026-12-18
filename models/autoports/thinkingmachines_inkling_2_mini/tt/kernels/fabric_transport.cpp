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
    constexpr uint32_t coordinates = 1 + phases * 2;
    constexpr uint32_t packet = 2048;
    constexpr uint32_t packets = (stride + packet - 1) / packet;
    const uint32_t rank = get_arg_val<uint32_t>(0);
    size_t connection_arg = coordinates + workers * 2;
    LineSender line;
    line.open<4>(rank, connection_arg);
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
    for (uint32_t phase = 0; phase < phases; ++phase) {
        const uint32_t barrier_addr = get_arg_val<uint32_t>(1 + phase * 2);
        const uint32_t data_addr = get_arg_val<uint32_t>(2 + phase * 2);
        // First rendezvous can overlap the producer's initial calculation.
        if (phase != 0) {
            submit.wait_min((phase + 1) * workers);
        }
        line.arrive(barrier_addr);
#if defined(COMPILE_FOR_BRISC)
        auto* barrier = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_addr);
        noc_semaphore_wait_min(barrier, 3);
        noc_semaphore_set(barrier, 0);
        if (phase == 0) {
            submit.wait_min(workers);
        }
        handshake.set(1);
#else
        handshake.wait(1);
#endif
        if (line.has_peers) {
            for (uint32_t offset = 0; offset < stride; offset += packet) {
                uint32_t addr = scratch + rank * stride + offset;
                noc.async_writes_flushed();
                fabric_multicast_noc_fused_unicast_with_atomic_inc(
                    &line.connection,
                    line.header,
                    addr,
                    (stride - offset < packet ? stride - offset : packet),
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                        safe_get_noc_addr(my_x[0], my_y[0], addr, 0),
                        safe_get_noc_addr(my_x[0], my_y[0], data_addr, 0),
                        1,
                        true},
                    1,
                    line.range);
            }
        }
        noc.async_writes_flushed();
#if defined(COMPILE_FOR_BRISC)
        auto* data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(data_addr);
        noc_semaphore_wait_min(data, 3 * packets);
        noc_semaphore_set(data, 0);
        handshake.wait(2);
        handshake.set(0);
        for (uint32_t c = 0; c < workers; ++c) {
            handshake.up(
                noc, get_arg_val<uint32_t>(coordinates + c * 2), get_arg_val<uint32_t>(coordinates + c * 2 + 1), 1);
        }
        noc.async_atomic_barrier();
#else
        handshake.set(2);
#endif
    }
#if defined(COMPILE_FOR_BRISC)
    submit.set(0);
#endif
    line.close();
    noc.async_full_barrier();
}
