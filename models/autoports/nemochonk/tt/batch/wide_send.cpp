// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Adapted from GPT-OSS fused_decode/kernels/boundary_sender.cpp. Each link owns
// alternate rows, each with its own delivery core and receive semaphore.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

#ifdef NEMO_EARLY_TP
#include "early_tp.hpp"
#endif
#ifndef NEMO_DIRECT_TP
#define NEMO_DIRECT_TP 0
#endif

void kernel_main() {
    constexpr uint32_t batch = get_compile_time_arg_val(0);
    constexpr uint32_t payload = get_compile_time_arg_val(1);
    constexpr uint32_t chunk = get_compile_time_arg_val(2);
    constexpr uint32_t producers = get_compile_time_arg_val(3);
    constexpr uint32_t link = get_compile_time_arg_val(4);
    constexpr uint32_t links = get_compile_time_arg_val(5);
    constexpr uint32_t packets = (payload + chunk - 1) / chunk;
    static_assert(packets <= 4);
    [[maybe_unused]] const uint32_t partial = get_arg_val<uint32_t>(0);
    const uint32_t output = get_arg_val<uint32_t>(1);
    const uint32_t sem = get_arg_val<uint32_t>(2);
    auto core = [](uint32_t row) { return get_arg_val<uint32_t>(3 + row); };
    auto addr = [](uint32_t xy, uint32_t offset) { return get_noc_addr(xy >> 16, xy & 65535, offset); };
    size_t arg_idx = 3 + batch;
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);
    PacketHeaderPool::reset();
#if NEMO_DIRECT_TP >= 2
    constexpr uint32_t waves = batch / links;
    static_assert(batch == 16 && links == 2 && payload == 6144);
    static_assert(sizeof(PACKET_HEADER_TYPE) <= 160 && 2 * packets * 160 <= 1024);
    cb_reserve_back(19, waves * (payload + 1024) / 2048);
    const uint32_t stage = get_write_ptr(19);
    auto buffer = [=](uint32_t wave) { return stage + wave * payload; };
    auto packet_header = [=](uint32_t wave, uint32_t offset) {
        return reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(
            stage + waves * payload + wave * 1024 + offset * 160);
    };
#else
    volatile PACKET_HEADER_TYPE* headers[2 * packets];
    for (uint32_t i = 0; i < 2 * packets; ++i) {
        headers[i] = PacketHeaderPool::allocate_header();
    }
    cb_reserve_back(19, 2 * payload / 2048);
    const uint32_t stage = get_write_ptr(19);
    auto buffer = [=](uint32_t wave) { return stage + (wave % 2) * payload; };
    auto packet_header = [&](uint32_t, uint32_t offset) { return headers[offset]; };
#endif
    auto setup = [&](uint32_t wave, uint32_t xy) {
        const auto dst = safe_get_noc_addr(xy >> 16, xy & 65535, output, 0);
        const auto target = safe_get_noc_addr(xy >> 16, xy & 65535, sem, 0);
        // Alternate which direction carries the opposite rank across row pairs.
        for (uint32_t p = 0; p < packets; ++p) {
            const auto bytes = p + 1 == packets ? payload - p * chunk : chunk;
            for (uint32_t dir = 0; dir < 2; ++dir) {
                auto* header = packet_header(wave, 2 * p + dir);
                const uint8_t hops = (wave % 2 == dir) ? 2 : 1;
                header->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops});
                if (p + 1 == packets) {
                    header->to_noc_fused_unicast_write_atomic_inc(
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst + p * chunk, target, 1, true}, bytes);
                } else {
                    header->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst + p * chunk}, bytes);
                }
            }
        }
    };
#if NEMO_DIRECT_TP >= 2
    // Build distinct headers during W1. No staged buffer is reused until the final barrier.
    for (uint32_t wave = 0; wave < waves; ++wave) {
        setup(wave, core(wave * links + link));
    }
#endif
    fabric.open_finish();
    auto start = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    if constexpr (link == 0) {
        noc_semaphore_wait(start, producers);
        for (uint32_t i = 1; i < links; ++i) {
            noc_semaphore_inc(addr(core(i), get_semaphore(0)), 1);
        }
    } else {
        noc_semaphore_wait(start, 1);
    }
#if NEMO_DIRECT_TP >= 3
    static_assert(producers == 32 && NEMO_DIRECT_TP <= 5);
#if NEMO_DIRECT_TP == 3
    // All eight receive slots are ready at this point. Keep their reads in flight together.
    for (uint32_t i = 0; i < waves; ++i) {
        noc_async_read(addr(core(i * links + link), partial), buffer(i), payload);
    }
    noc_async_read_barrier();
#elif NEMO_DIRECT_TP == 4
    // W2 landed in the sender's staging area. Publish every local copy
    // before the first local semaphore increment. Network packets are independent.
    for (uint32_t i = 0; i < waves; ++i) {
        noc_async_write(buffer(i), addr(core(i * links + link), output), payload);
    }
    noc_async_write_barrier();
#endif
#else
    noc_async_read(addr(core(link), partial), buffer(0), payload);
#endif
    for (uint32_t wave = 0; wave < batch / links; ++wave) {
        const auto row = wave * links + link;
        const auto xy = core(row);
#ifdef NEMO_EARLY_TP
        static_assert(links == 2 && producers == 56 && batch == 16 && payload == 8192);
        if (const auto id = early_tp::ready(wave * links)) {
            // All shared branches were ready before wave zero. Each
            // remaining group needs only the 24 routed down columns.
            auto* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id));
            noc_semaphore_wait(done, link == 0 ? 24 : 1);
            if constexpr (link == 0) {
                noc_semaphore_inc(addr(core(1), get_semaphore(id)), 1);
            }
            noc_async_read(addr(xy, partial), buffer(wave), payload);
        }
#endif
#if NEMO_DIRECT_TP < 2
        setup(wave, xy);
#endif
#if NEMO_DIRECT_TP < 3
        noc_async_read_barrier();
        if (row + links < batch
#ifdef NEMO_EARLY_TP
            && !early_tp::ready((wave + 1) * links)
#endif
        ) {
            noc_async_read(addr(core(row + links), partial), buffer(wave + 1), payload);
        }
#endif
#if !NEMO_DIRECT_TP
        noc_async_write(buffer(wave), addr(xy, output), payload);
#endif
        for (uint32_t p = 0; p < packets; ++p) {
            const uint32_t bytes = p + 1 == packets ? payload - p * chunk : chunk;
            const auto src = buffer(wave) + p * chunk;
            auto& fwd = fabric.get_forward_connection();
            fwd.wait_for_empty_write_slot();
            fwd.send_payload_without_header_non_blocking_from_address(src, bytes);
            fwd.send_payload_flush_non_blocking_from_address(
                (uint32_t)packet_header(wave, 2 * p), sizeof(PACKET_HEADER_TYPE));
            auto& bwd = fabric.get_backward_connection();
            bwd.wait_for_empty_write_slot();
            bwd.send_payload_without_header_non_blocking_from_address(src, bytes);
            bwd.send_payload_flush_non_blocking_from_address(
                (uint32_t)packet_header(wave, 2 * p + 1), sizeof(PACKET_HEADER_TYPE));
        }
#if NEMO_DIRECT_TP < 2
        noc_async_write_barrier();
#endif
        // For direct delivery, producers have already drained their W2 writes before notifying link 0.
        noc_semaphore_inc(addr(xy, sem), 1);
    }
#if NEMO_DIRECT_TP >= 2
    noc_async_write_barrier();
#endif
    fabric.close();
    noc_async_atomic_barrier();
}
