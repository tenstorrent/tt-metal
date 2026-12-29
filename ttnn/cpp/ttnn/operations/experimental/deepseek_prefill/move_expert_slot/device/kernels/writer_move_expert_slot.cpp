// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writes this lane's staged chunks to the same bank offsets of dst: local NoC writes, or fabric unicast writes
// to the peer chip after its READY bit (see move_expert_slot_program_factory.cpp for the handshake).

#include <algorithm>
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

constexpr uint32_t kHeaders = 4;  // reused only after a flush

void kernel_main() {
    constexpr uint32_t cb_stage = get_compile_time_arg_val(0);
    constexpr uint32_t chunk_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t chunks_per_batch = get_compile_time_arg_val(2);
    constexpr bool remote = get_compile_time_arg_val(3);
    constexpr uint32_t batch_bytes = chunk_bytes * chunks_per_batch;

    size_t arg = 0;
    const uint32_t dst_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t bytes_per_bank = get_arg_val<uint32_t>(arg++);
    const uint32_t first_bank = get_arg_val<uint32_t>(arg++);
    const uint32_t bank_step = get_arg_val<uint32_t>(arg++);
    const uint32_t num_banks = get_arg_val<uint32_t>(arg++);

    if constexpr (!remote) {
        for (uint32_t bank = first_bank; bank < num_banks; bank += bank_step) {
            for (uint32_t batch = 0; batch < bytes_per_bank; batch += batch_bytes) {
                cb_wait_front(cb_stage, chunks_per_batch);
                const uint32_t size = std::min(batch_bytes, bytes_per_bank - batch);
                noc_async_write(get_read_ptr(cb_stage), get_noc_addr_from_bank_id<true>(bank, dst_addr + batch), size);
                noc_async_writes_flushed();
                cb_pop_front(cb_stage, chunks_per_batch);
            }
        }
        noc_async_write_barrier();
        return;
    }

    const uint32_t hops = get_arg_val<uint32_t>(arg++);
    const uint32_t ready_sem_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t done_sem_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t ready_bit = get_arg_val<uint32_t>(arg++);
    const uint32_t peer_noc_x = get_arg_val<uint32_t>(arg++);
    const uint32_t peer_noc_y = get_arg_val<uint32_t>(arg++);

    auto connection = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    connection.open();
    volatile tt_l1_ptr PACKET_HEADER_TYPE* headers[kHeaders];
    for (uint32_t h = 0; h < kHeaders; ++h) {
        headers[h] = PacketHeaderPool::allocate_header();
        fabric_set_unicast_route<false>(
            reinterpret_cast<volatile tt_l1_ptr tt::tt_fabric::LowLatencyPacketHeader*>(headers[h]), hops);
    }

    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem_addr);
    do {
        invalidate_l1_cache();
    } while ((*ready & ready_bit) == 0);
    noc_semaphore_inc(get_noc_addr(ready_sem_addr), 0u - ready_bit);
    noc_async_atomic_barrier();

    uint32_t next_header = 0;
    for (uint32_t bank = first_bank; bank < num_banks; bank += bank_step) {
        for (uint32_t batch = 0; batch < bytes_per_bank; batch += batch_bytes) {
            cb_wait_front(cb_stage, chunks_per_batch);
            const uint32_t l1 = get_read_ptr(cb_stage);
            const uint32_t batch_end = std::min(batch + batch_bytes, bytes_per_bank);
            for (uint32_t offset = batch; offset < batch_end; offset += chunk_bytes) {
                const uint32_t size = std::min(chunk_bytes, batch_end - offset);
                if (next_header == kHeaders) {
                    noc_async_writes_flushed();
                    next_header = 0;
                }
                auto* header = headers[next_header++];
                // The peer's router writes on its own NoC.
                header->to_noc_unicast_write(
                    tt::tt_fabric::NocUnicastCommandHeader{
                        get_noc_addr_from_bank_id<true>(bank, dst_addr + offset, edm_to_local_chip_noc)},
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

    auto* done_header = headers[0];
    done_header->to_noc_unicast_atomic_inc(
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{get_noc_addr(peer_noc_x, peer_noc_y, done_sem_addr), 1, true});
    connection.wait_for_empty_write_slot();
    connection.send_payload_flush_blocking_from_address(
        reinterpret_cast<uint32_t>(done_header), sizeof(PACKET_HEADER_TYPE));
    while (connection.get_num_free_write_slots() != connection.num_buffers_per_channel) {
    }
    connection.close();
}
