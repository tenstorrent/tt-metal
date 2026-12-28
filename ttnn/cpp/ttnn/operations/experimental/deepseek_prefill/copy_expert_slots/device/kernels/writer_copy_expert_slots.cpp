// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sends this lane's copies over one fabric connection; see copy_expert_slots_program_factory.cpp for the handshake.

#include <algorithm>
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "copy_list.hpp"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

constexpr uint32_t kHeaders = 4;  // reused only after a flush
constexpr uint32_t kReadyBits = 8;

FORCE_INLINE void set_hops(volatile tt_l1_ptr PACKET_HEADER_TYPE* header, uint32_t hops) {
    fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr tt::tt_fabric::LowLatencyPacketHeader*>(header), hops);
}

void kernel_main() {
    constexpr uint32_t cb_list = get_compile_time_arg_val(0);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(1);
    constexpr uint32_t chunk_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t chunks_per_batch = get_compile_time_arg_val(3);
    constexpr uint32_t num_kinds = get_compile_time_arg_val(5);
    constexpr auto bytes_per_bank = make_array_from_ct_args<6>(std::make_index_sequence<num_kinds>{});
    constexpr uint32_t batch_bytes = chunk_bytes * chunks_per_batch;

    size_t arg = 0;
    const uint32_t first_bank = get_arg_val<uint32_t>(arg++);
    const uint32_t bank_step = get_arg_val<uint32_t>(arg++);
    const uint32_t num_banks = get_arg_val<uint32_t>(arg++);
    const uint32_t ready_sem_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t done_sem_addr = get_arg_val<uint32_t>(arg++);
    // Chips ahead that this lane can reach, and chips behind that can reach this one.
    const uint32_t ahead = get_arg_val<uint32_t>(arg++);
    const uint32_t behind = get_arg_val<uint32_t>(arg++);
    const uint32_t noc_y = get_arg_val<uint32_t>(arg++);
    const uint32_t noc_x = get_arg_val<uint32_t>(arg++);
    const uint32_t opposite_noc_x = get_arg_val<uint32_t>(arg++);

    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem_addr);
    auto* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done_sem_addr);

    if (ahead > 0) {
        auto connection = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
        connection.open();
        volatile tt_l1_ptr PACKET_HEADER_TYPE* headers[kHeaders];
        for (auto& header : headers) {
            header = PacketHeaderPool::allocate_header();
        }
        auto send_atomic = [&](uint32_t hops, uint32_t x, uint32_t sem_addr, uint32_t value) {
            noc_async_writes_flushed();
            set_hops(headers[0], hops);
            headers[0]->to_noc_unicast_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{get_noc_addr(x, noc_y, sem_addr), value, true});
            connection.wait_for_empty_write_slot();
            connection.send_payload_flush_blocking_from_address(
                reinterpret_cast<uint32_t>(headers[0]), sizeof(PACKET_HEADER_TYPE));
        };
        // The chip `hops` ahead sees this chip `hops` ahead of its opposite lane.
        for (uint32_t hops = 1; hops <= ahead; ++hops) {
            send_atomic(hops, opposite_noc_x, ready_sem_addr, 1u << (kReadyBits * (hops - 1)));
        }

        uint32_t is_ready = 0;
        auto wait_ready = [&](uint32_t hops) {
            if (is_ready & (1u << hops)) {
                return;
            }
            const uint32_t shift = kReadyBits * (hops - 1);
            do {
                invalidate_l1_cache();
            } while (((*ready >> shift) & ((1u << kReadyBits) - 1)) == 0);
            // Subtract: a peer may already signal its next launch.
            noc_semaphore_inc(get_noc_addr(ready_sem_addr), 0u - (1u << shift));
            noc_async_atomic_barrier();
            is_ready |= 1u << hops;
        };

        cb_wait_front(cb_list, 1);
        const auto* list = reinterpret_cast<const tt_l1_ptr CopyList*>(get_read_ptr(cb_list));
        uint32_t next_header = 0;
        for (uint32_t i = 0; i < list->count; ++i) {
            const Copy copy = list->copies[i];
            const uint32_t size_per_bank = bytes_per_bank[copy.kind];
            wait_ready(copy.hops);
            for (uint32_t bank = first_bank; bank < num_banks; bank += bank_step) {
                for (uint32_t batch = 0; batch < size_per_bank; batch += batch_bytes) {
                    cb_wait_front(cb_stage, chunks_per_batch);
                    const uint32_t l1 = get_read_ptr(cb_stage);
                    const uint32_t batch_end = std::min(batch + batch_bytes, size_per_bank);
                    for (uint32_t offset = batch; offset < batch_end; offset += chunk_bytes) {
                        const uint32_t size = std::min(chunk_bytes, batch_end - offset);
                        if (next_header == kHeaders) {
                            noc_async_writes_flushed();
                            next_header = 0;
                        }
                        auto* header = headers[next_header++];
                        set_hops(header, copy.hops);
                        // The peer's router writes on its own NoC.
                        header->to_noc_unicast_write(
                            tt::tt_fabric::NocUnicastCommandHeader{
                                get_noc_addr_from_bank_id<true>(bank, copy.dst_addr + offset, edm_to_local_chip_noc)},
                            size);
                        connection.wait_for_empty_write_slot();
                        connection.send_payload_without_header_non_blocking_from_address(l1 + (offset - batch), size);
                        connection.send_payload_flush_non_blocking_from_address(
                            reinterpret_cast<uint32_t>(header), sizeof(PACKET_HEADER_TYPE));
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_stage, chunks_per_batch);
                }
            }
        }

        for (uint32_t hops = 1; hops <= ahead; ++hops) {
            wait_ready(hops);
            send_atomic(hops, noc_x, done_sem_addr, 1);
        }
        while (connection.get_num_free_write_slots() != connection.num_buffers_per_channel) {
        }
        connection.close();
    }

    if (behind > 0) {
        noc_semaphore_wait_min(done, behind);
        noc_semaphore_inc(get_noc_addr(done_sem_addr), 0u - behind);
        noc_async_atomic_barrier();
    }
}
