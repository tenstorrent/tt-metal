// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// TP4 prefill. Adapted from GPT-OSS boundary_sender.cpp for streamed
// DRAM rows and disjoint receive workers holding statically allocated CBs.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "../markers.hpp"

void kernel_main() {
    Markers stamps;
    stamps.clear_totals(0);
    stamps.mark(0);
#ifdef MOE_PAYLOAD
    constexpr uint32_t payload_pages = 4;
#else
    constexpr uint32_t payload_pages = 3;
#endif
    constexpr uint32_t payload_bytes = payload_pages * 2048;
    constexpr uint32_t workers = get_compile_time_arg_val(0), chunk = get_compile_time_arg_val(1);
    uint32_t rank = get_arg_val<uint32_t>(0), rows = get_arg_val<uint32_t>(1);
    uint32_t sync = get_arg_val<uint32_t>(2), sx = get_arg_val<uint32_t>(3), sy = get_arg_val<uint32_t>(4);
    size_t arg = 5 + workers;
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);
    PacketHeaderPool::reset();
    volatile PACKET_HEADER_TYPE* hdr[2] = {PacketHeaderPool::allocate_header(), PacketHeaderPool::allocate_header()};
    auto& fwd = fabric.get_forward_connection();
    auto& bwd = fabric.get_backward_connection();
    fabric.open_finish();
    auto registered = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
    noc_semaphore_wait(registered, workers);
    stamps.mark(1);
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sync);
    constexpr uint32_t link = get_compile_time_arg_val(2), links = get_compile_time_arg_val(3);
    const uint32_t base = get_write_ptr(4) + rank * payload_bytes;
#if defined(NEMO_DSA_PUBLISH) || defined(NEMO_MOE_PUBLISH) || defined(NEMO_GDP_PUBLISH)
#define NEMO_BATCH_PUBLISH
    // Consecutive rows on one link occupy contiguous slots in CB15.
    // No batch crosses a 64-row panel, a heartbeat or the CB ring end.
#ifdef NEMO_MOE_PUBLISH
    constexpr uint32_t batch = NEMO_MOE_PUBLISH;
    static_assert(links == 2 && 32 % batch == 0 && payload_pages == 4 && NEMO_MOE_WINDOW == 128);
#elif defined(NEMO_GDP_PUBLISH)
    constexpr uint32_t batch = NEMO_GDP_PUBLISH;
    static_assert(links == 2 && 32 % batch == 0 && payload_pages == 3 && workers == 32);
#else
    constexpr uint32_t batch = NEMO_DSA_PUBLISH;
    static_assert(links == 2 && 32 % batch == 0 && payload_pages == 3);
#endif
    uint64_t local[batch];
#endif
    for (uint32_t i = link; i < rows; i += links) {
        // Reusing peer static CBs requires every rank to have entered
        // this operation. Further heartbeats bound continuous multicast
        // bursts to 32 local rows. Reset only after all epochs arrived.
        constexpr uint32_t burst = 32;
        if ((i / links) % burst == 0) {
#ifdef NEMO_GDP_CADENCE
            static_assert(links == 2 && workers == 32);
            stamps.wave(0, i);
#endif
#ifdef NEMO_PROFILE
            // First and last quarters include startup and drain.
            if (i % (rows / 4) < links) {
                stamps.mark(8 + i / (rows / 4));
            }
            const uint32_t begin = stamps.cycles();
#endif
#ifdef NEMO_GDP_STREAM
            // Only enter the heartbeat for the next 128-row stripe after
            // every local receiver has consumed its previous generation.
            if (i >= 512 && i % 128 < links) {
                noc_semaphore_wait_min(registered, workers * (2 + (i - 512) / 128));
            }
#elif defined(MOE_PAYLOAD)
            // Pair the existing cross-rank heartbeat with local credits.
            // Every worker has consumed window n before any sender on
            // any rank may overwrite its 16 receive slots in n+1.
            constexpr uint32_t window = NEMO_MOE_WINDOW;
#ifdef NEMO_HALF_CREDIT
            // A burst is exactly one half panel across the two links.
            // Sem5 counts registration plus second halves. Sem7 counts
            // first halves. The cross-rank heartbeat follows both waits.
            static_assert(window == 128 && links * burst == 64);
            if (i >= 256) {
                const uint32_t prior = (i - 256) / window;
                if (i % window < links) {
                    auto first = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7));
                    noc_semaphore_wait_min(first, workers * (1 + prior));
                } else {
                    noc_semaphore_wait_min(registered, workers * (2 + prior));
                }
            }
#else
            if (i >= 256 && i % window < links) {
#ifdef NEMO_PAIR_TAIL
                // Consume credits separately so faster helpers cannot
                // advance another slot's barrier.
                constexpr auto odd = 7;
                const bool second = i % 256 >= window;
                auto credits = second ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(odd)) : registered;
                noc_semaphore_wait_min(credits, workers * (i / 256 + !second));
#else
                noc_semaphore_wait_min(registered, workers * (2 + (i - 256) / window));
#endif
            }
#endif
#endif
#ifdef NEMO_GDP_CADENCE
            stamps.wave(1, i);
#endif
            for (uint32_t j = 0; j < 2; ++j) {
                hdr[j]->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(2 - j)});
                hdr[j]->to_noc_unicast_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(sx, sy, sync, 0), 1, true});
            }
            fwd.wait_for_empty_write_slot();
            fwd.send_payload_flush_blocking_from_address((uint32_t)hdr[0], sizeof(PACKET_HEADER_TYPE));
            bwd.wait_for_empty_write_slot();
            bwd.send_payload_flush_blocking_from_address((uint32_t)hdr[1], sizeof(PACKET_HEADER_TYPE));
            uint32_t epoch = (i / links) / burst + 1;
            noc_semaphore_wait_min(ready, 3 * epoch);
            if (epoch * burst * links + link >= rows) {
                noc_semaphore_set(ready, 0);
            }
#ifdef NEMO_PROFILE
            stamps.data[4] = stamps.data[4] + (stamps.cycles() - begin);
#endif
#ifdef NEMO_GDP_CADENCE
            stamps.wave(2, i);
#endif
        }
        uint32_t xy = get_arg_val<uint32_t>(5 + i % workers), x = xy >> 16, y = xy & 65535;
        uint32_t index = i / workers;
#if defined(MOE_PAYLOAD) || defined(NEMO_GDP_STREAM)
        index %= 16;
#endif
        uint32_t slot = base + index * 4 * payload_bytes;
#ifdef MOE_PAYLOAD
        uint32_t arrival = get_semaphore((i % 256) / NEMO_MOE_WINDOW);
#elif defined(NEMO_ROW_READY)
        uint32_t arrival = get_write_ptr(53) + index * 64;
#else
        uint32_t arrival = get_semaphore(5);
#endif
#ifdef NEMO_BATCH_PUBLISH
        const uint32_t row = (i / links) % batch;
        if (!row) {
            stamps.accumulate(5, [&]() { cb_wait_front(15, batch * payload_pages); });
        }
        local[row] = get_noc_addr(x, y, arrival);
        const uint32_t src = get_read_ptr(15) + row * payload_bytes;
#else
        stamps.accumulate(5, [&]() { cb_wait_front(15, payload_pages); });
        const uint32_t src = get_read_ptr(15);
#endif
#ifdef NEMO_GDP_CADENCE
        if (i % 64 < links) {
            stamps.wave(3, i);
        }
#endif
#ifndef NEMO_LOCAL_W2
        noc_async_write(src, get_noc_addr(x, y, slot), payload_bytes);
#endif
        for (uint32_t offset = 0; offset < payload_bytes; offset += chunk) {
            uint32_t bytes = payload_bytes - offset < chunk ? payload_bytes - offset : chunk;
            const uint64_t dst = safe_get_noc_addr(x, y, slot + offset, 0);
            const uint64_t sem = safe_get_noc_addr(x, y, arrival, 0);
            noc_async_writes_flushed();
            for (uint32_t j = 0; j < 2; ++j) {
                bool long_route = ((i / links) & 1) == j;
                hdr[j]->to_chip_multicast(
                    tt::tt_fabric::MulticastRoutingCommandHeader{1, static_cast<uint8_t>(1 + long_route)});
                hdr[j]->to_noc_fused_unicast_write_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, sem, 1, true}, bytes);
            }
            fwd.wait_for_empty_write_slot();
            fwd.send_payload_without_header_non_blocking_from_address(src + offset, bytes);
            fwd.send_payload_flush_non_blocking_from_address((uint32_t)hdr[0], sizeof(PACKET_HEADER_TYPE));
            bwd.wait_for_empty_write_slot();
            bwd.send_payload_without_header_non_blocking_from_address(src + offset, bytes);
            bwd.send_payload_flush_non_blocking_from_address((uint32_t)hdr[1], sizeof(PACKET_HEADER_TYPE));
        }
#ifdef NEMO_BATCH_PUBLISH
        if (row + 1 == batch) {
            // Even with W2 already in the receive slot, the fabric
            // payloads must drain before CB15 can be reused.
            stamps.accumulate(6, [&]() { noc_async_write_barrier(); });
            for (uint32_t j = 0; j < batch; ++j) {
                noc_semaphore_inc(local[j], 1);
            }
            cb_pop_front(15, batch * payload_pages);
        }
#else
        stamps.accumulate(6, [&]() { noc_async_write_barrier(); });
        noc_semaphore_inc(get_noc_addr(x, y, arrival), 1);
        cb_pop_front(15, payload_pages);
#endif
#ifdef NEMO_GDP_CADENCE
        if (i % 64 + links >= 64) {
            stamps.wave(4, i);
        }
#endif
    }
    noc_async_atomic_barrier();
    stamps.mark(2);
    fabric.close();
#ifdef NEMO_PROFILE
    stamps.mark(3);
    stamps.write(TensorAccessorArgs<4>(), 80 + link);
#ifdef NEMO_GDP_CADENCE
    stamps.save_waves(TensorAccessorArgs<4>(), 66 + link, 5);
#endif
#endif
}
