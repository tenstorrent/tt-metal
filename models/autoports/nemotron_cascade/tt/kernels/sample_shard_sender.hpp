// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Exchange six small reductions instead of broadcasting 32,768
// logits per chip. Local worker 0 supplies its contribution in CB0. Separate
// global addresses permit a fast rank to send before a peer has launched.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

void kernel_main() {
    const uint32_t buffer = get_arg_val<uint32_t>(0);
    const uint32_t x = get_arg_val<uint32_t>(3);
    const uint32_t y = get_arg_val<uint32_t>(2);
    const uint32_t rank = get_arg_val<uint32_t>(12);
    size_t arg = 16;
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);
    PacketHeaderPool::reset();
    auto* forward = PacketHeaderPool::allocate_header();
    auto* backward = PacketHeaderPool::allocate_header();
    fabric.open_finish();

    // 1 = all padding, 2 = greedy, 3 = nucleus.
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
#if (BATCH_SIZE > 2 || defined(BOUND_SUM))
    // The worker publishes a size and a distinct payload for each
    // reduction. A terminal increment of 128 closes this queue. The
    // queue holds at most four draws with up to seven exchanges per draw.
    static_assert(BATCH_SIZE <= 8);
    for (uint32_t phase = 0; phase <= ((BATCH_SIZE + 1) / 2) * 7; ++phase) {
        noc_semaphore_wait_min(ready, phase + 1);
        if (*ready == 128 + phase) {
            break;
        }
        const uint32_t bytes = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(0) + 16384 + phase * 32);
#else
    auto* mode = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    noc_semaphore_wait_min(mode, 1);
    const uint32_t count = *mode == 3 ? 6 : *mode - 1;
    for (uint32_t phase = 0; phase < count; ++phase) {
        noc_semaphore_wait_min(ready, phase + 1);
#ifdef FAST_PEAK
        // A single-token nucleus still needs both max and high histogram
        // packets, even if their producer has already signalled termination.
        if (phase >= 2 && *ready >= 64) {
            break;
        }
#endif
        const uint32_t bytes = phase == 1 ? 512 : (phase == 2 || phase == 3 ? 256 : 32);
#endif
        const uint32_t slot = BATCH_SIZE >= 2 ? phase % 2 : phase;
        const auto dst = safe_get_noc_addr(x, y, buffer + (slot * 4 + rank) * 512, 0);
        const auto sem = safe_get_noc_addr(x, y, get_arg_val<uint32_t>(phase % 2 ? 13 : 1), 0);
        const auto cmd = tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, sem, 1, true};
        auto send = [&](auto& conn, volatile PACKET_HEADER_TYPE* hdr, uint8_t hops) {
            hdr->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops});
            hdr->to_noc_fused_unicast_write_atomic_inc(cmd, bytes);
            conn.wait_for_empty_write_slot();
            conn.send_payload_without_header_non_blocking_from_address(get_write_ptr(0) + phase * 512, bytes);
            conn.send_payload_flush_non_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
        };
        send(fabric.get_forward_connection(), forward, 1 + phase % 2);
        send(fabric.get_backward_connection(), backward, 2 - phase % 2);
        noc_async_writes_flushed();
    }
    fabric.close();
}
