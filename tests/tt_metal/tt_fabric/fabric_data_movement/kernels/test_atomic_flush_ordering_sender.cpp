// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sender kernel for fabric atomic-inc flush ordering verification.
//
// Runs on Chip 0 BRISC. Streams `num_packets` payload writes paired with an atomic
// increment targeting a distinct semaphore core S on Chip 1, while payloads target
// core P on Chip 1 in an R-slot ring paced by credits returned from S.

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

#include "test_atomic_flush_ordering_common.hpp"

using namespace tt::tt_fabric::atomic_flush_ordering;

namespace {

FORCE_INLINE void wait_for_credits(volatile tt_l1_ptr uint32_t* credit_sem_ptr, uint32_t required_credits) {
    while (true) {
        invalidate_l1_cache();
        if (*credit_sem_ptr >= required_credits) {
            return;
        }
    }
}

FORCE_INLINE void fill_payload_slot(uint32_t slot_addr, uint32_t num_words, uint32_t one_based_packet_idx) {
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_addr);
    for (uint32_t w = 0; w < num_words; ++w) {
        dst[w] = tt::tt_fabric::fabric_router_tests::fused_atomic_inc_pattern_word(one_based_packet_idx, w);
    }
    // Drain the L1 stores before the NoC NIU reads this slot.
    (void)ckernel::load_blocking(&dst[num_words - 1]);
}

}  // namespace

void kernel_main() {
    constexpr bool kIs2DFabric = get_compile_time_arg_val(0) != 0;
    constexpr bool kFlushEnabled = get_compile_time_arg_val(1) != 0;
    constexpr auto kSendMode = static_cast<SendMode>(get_compile_time_arg_val(2));

    static_assert(
        kIs2DFabric == std::is_same_v<PACKET_HEADER_TYPE, tt::tt_fabric::HybridMeshPacketHeader>,
        "Host is_2d_fabric compile-time arg must match fabric PACKET_HEADER_TYPE");
    static_assert(
        kSendMode == SendMode::FusedWriteAtomicInc || kSendMode == SendMode::ScatterWriteAtomicInc ||
            kSendMode == SendMode::WriteBurstThenAtomicInc,
        "Unsupported SendMode in sender kernel");

    size_t arg_idx = 0;
    const uint32_t src_base_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t credit_sem_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_payload0_noc_x = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_payload0_noc_y = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_payload0_base_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_payload1_noc_x = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_payload1_noc_y = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_payload1_base_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_sem_noc_x = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_sem_noc_y = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_sem_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t payload_size_bytes = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t num_iterations = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_chip_or_hops = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dst_mesh_id = get_arg_val<uint32_t>(arg_idx++);

    ASSERT(payload_size_bytes >= kTailCheckBytes);
    ASSERT(payload_size_bytes % sizeof(uint32_t) == 0);

    auto fabric_connection =
        tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg_idx);
    fabric_connection.open();

    const uint64_t dst_sem_noc_addr = safe_get_noc_addr(
        static_cast<uint8_t>(dst_sem_noc_x),
        static_cast<uint8_t>(dst_sem_noc_y),
        dst_sem_addr,
        tt::tt_fabric::edm_to_local_chip_noc);
    volatile tt_l1_ptr uint32_t* credit_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(credit_sem_addr);

    const uint32_t payload_words = payload_size_bytes / sizeof(uint32_t);

    if constexpr (kSendMode == SendMode::FusedWriteAtomicInc) {
        static_assert(kRingSlots == 1, "FusedWriteAtomicInc assumes single ping-pong slot for invariant header");
        const uint64_t dst_payload0_noc_addr = safe_get_noc_addr(
            static_cast<uint8_t>(dst_payload0_noc_x),
            static_cast<uint8_t>(dst_payload0_noc_y),
            dst_payload0_base_addr,
            tt::tt_fabric::edm_to_local_chip_noc);

        // Write the packet header to l1
        auto* hdr = PacketHeaderPool::allocate_header();
        set_unicast_route(hdr, dst_chip_or_hops, dst_mesh_id);
        hdr->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                dst_payload0_noc_addr, dst_sem_noc_addr, /*val=*/1u, /*flush=*/kFlushEnabled},
            payload_size_bytes);

        for (uint32_t k = 0; k < num_iterations; ++k) {
            // Ensure we have a credit for the next packet before writing it out
            if (k > 0) {
                wait_for_credits(credit_sem_ptr, k);
            }
            // Write the payload to l1
            fill_payload_slot(src_base_addr, payload_words, k + 1u);

            // Wait for a free slot in the edm's packet buffer
            fabric_connection.wait_for_empty_write_slot();
            // Send the payload + packet header to the edm slot
            fabric_connection.send_current_slot_non_blocking(
                src_base_addr, payload_size_bytes, reinterpret_cast<uintptr_t>(hdr));
        }
    } else if constexpr (kSendMode == SendMode::ScatterWriteAtomicInc) {
        static_assert(kRingSlots == 1, "ScatterWriteAtomicInc assumes single ping-pong slot for invariant header");
        // Ensure payload size is multiple of 2 * kTailCheckBytes as we have two scatter chunks that each need to have
        // a tail check region
        ASSERT(payload_size_bytes >= 2u * kTailCheckBytes && payload_size_bytes % (2u * kTailCheckBytes) == 0);
        const uint32_t chunk_bytes = payload_size_bytes / 2u;

        // Payload chunk addresses
        const uint64_t dst_payload0_noc_addr = safe_get_noc_addr(
            static_cast<uint8_t>(dst_payload0_noc_x),
            static_cast<uint8_t>(dst_payload0_noc_y),
            dst_payload0_base_addr,
            tt::tt_fabric::edm_to_local_chip_noc);
        const uint64_t dst_payload1_noc_addr = safe_get_noc_addr(
            static_cast<uint8_t>(dst_payload1_noc_x),
            static_cast<uint8_t>(dst_payload1_noc_y),
            dst_payload1_base_addr,
            tt::tt_fabric::edm_to_local_chip_noc);

        // Write the packet header to l1
        auto* hdr = PacketHeaderPool::allocate_header();
        set_unicast_route(hdr, dst_chip_or_hops, dst_mesh_id);
        hdr->to_noc_fused_unicast_scatter_write_atomic_inc(
            tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader{
                {dst_payload0_noc_addr, dst_payload1_noc_addr},
                dst_sem_noc_addr,
                {static_cast<uint16_t>(chunk_bytes)},
                /*val=*/1u,
                /*flush=*/kFlushEnabled},
            payload_size_bytes);

        for (uint32_t k = 0; k < num_iterations; ++k) {
            // Ensure we have a credit for the next packet before writing it out
            if (k > 0) {
                wait_for_credits(credit_sem_ptr, k);
            }
            // Write payload to l1. First half of src_base_addr scatters to P0, second half scatters to P1.
            fill_payload_slot(src_base_addr, payload_words, k + 1u);

            // Wait for a free slot in the edm's packet buffer
            fabric_connection.wait_for_empty_write_slot();
            // Send the payload + packet header to the edm slot
            fabric_connection.send_current_slot_non_blocking(
                src_base_addr, payload_size_bytes, reinterpret_cast<uintptr_t>(hdr));
        }
    } else if constexpr (kSendMode == SendMode::WriteBurstThenAtomicInc) {
        // Pre-populate one invariant header per burst slot plus one trailing atomic-inc header
        // so all M writes and the atomic increment launch back-to-back with no header stalls.
        volatile tt_l1_ptr PACKET_HEADER_TYPE* write_hdrs[kBurstWrites];
        for (uint32_t m = 0; m < kBurstWrites; ++m) {
            const uint64_t dst_slot_noc_addr = safe_get_noc_addr(
                static_cast<uint8_t>(dst_payload0_noc_x),
                static_cast<uint8_t>(dst_payload0_noc_y),
                dst_payload0_base_addr + m * payload_size_bytes,
                tt::tt_fabric::edm_to_local_chip_noc);
            write_hdrs[m] = PacketHeaderPool::allocate_header();
            set_unicast_route(write_hdrs[m], dst_chip_or_hops, dst_mesh_id);
            write_hdrs[m]->to_noc_unicast_write(
                tt::tt_fabric::NocUnicastCommandHeader{dst_slot_noc_addr}, payload_size_bytes);
        }

        // Write the atomic-inc packet header to l1
        auto* inc_hdr = PacketHeaderPool::allocate_header();
        set_unicast_route(inc_hdr, dst_chip_or_hops, dst_mesh_id);
        inc_hdr->to_noc_unicast_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{dst_sem_noc_addr, /*val=*/1u, /*flush=*/kFlushEnabled});

        for (uint32_t k = 0; k < num_iterations; ++k) {
            // Ensure we have a credit for the next packet before writing it out
            if (k > 0) {
                wait_for_credits(credit_sem_ptr, k);
            }
            // Fill all burst slots up front so the ERISC receives all M writes back-to-back
            // across distinct RX completion TRIDs before the trailing atomic increment arrives.
            for (uint32_t m = 0; m < kBurstWrites; ++m) {
                fill_payload_slot(src_base_addr + m * payload_size_bytes, payload_words, k * kBurstWrites + m + 1u);
            }

            for (uint32_t m = 0; m < kBurstWrites; ++m) {
                // Wait for a free slot in the edm's packet buffer
                fabric_connection.wait_for_empty_write_slot();
                // Send the payload + packet header to the edm slot
                fabric_connection.send_current_slot_non_blocking(
                    src_base_addr + m * payload_size_bytes,
                    payload_size_bytes,
                    reinterpret_cast<uintptr_t>(write_hdrs[m]));
            }
            // Wait for a free slot in the edm's packet buffer
            fabric_connection.wait_for_empty_write_slot();
            // Send the atomic-inc packet to the edm slot
            fabric_connection.send_payload_flush_non_blocking_from_address(
                reinterpret_cast<uintptr_t>(inc_hdr), sizeof(PACKET_HEADER_TYPE));
        }
    }

    // Wait for the observer to verify every iteration before closing the connection.
    wait_for_credits(credit_sem_ptr, num_iterations);
    noc_async_writes_flushed();
    fabric_connection.close();
}
