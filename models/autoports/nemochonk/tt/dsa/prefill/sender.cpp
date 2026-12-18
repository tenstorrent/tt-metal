// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "common.hpp"

// All workers use the same IDS CB layout. A rank owns QUERIES rows, in its
// own contiguous block. Other ranks send directly to their corresponding
// blocks on that worker. The sender only stages a single outgoing block.
void kernel_main() {
    using namespace pf;
    constexpr uint32_t chunk = get_compile_time_arg_val(11);
    constexpr uint32_t block = TOP * 4 * LOCAL_ROWS;
    const uint32_t rank = get_arg_val<uint32_t>(0);
    const uint32_t entry = get_arg_val<uint32_t>(1);
    const uint32_t sender = get_arg_val<uint32_t>(2);
    size_t arg = 3 + WORKERS;
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);
    PacketHeaderPool::reset();
    auto fwd = PacketHeaderPool::allocate_header();
    auto bwd = PacketHeaderPool::allocate_header();
    cb_reserve_back(IDS, 4 * ID_ROWS);
    const uint32_t addr = get_write_ptr(IDS) + rank * block;
    fabric.open_finish();

    auto broadcast = [&](uint32_t xy, uint32_t offset, uint32_t bytes, uint32_t semaphore) {
        const auto dst = safe_get_noc_addr(xy >> 16, xy & 65535, addr + offset, 0);
        auto send = [&](auto& conn, volatile PACKET_HEADER_TYPE* hdr, uint8_t hops) {
            hdr->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{1, hops});
            if (!bytes) {
                const auto ack = safe_get_noc_addr(xy >> 16, xy & 65535, semaphore, 0);
                hdr->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{ack, 1});
            } else if (semaphore) {
                const auto ack = safe_get_noc_addr(xy >> 16, xy & 65535, semaphore, 0);
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, ack, 1, true}, bytes);
            } else {
                hdr->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst}, bytes);
            }
            conn.wait_for_empty_write_slot();
            if (bytes) {
                conn.send_payload_without_header_non_blocking_from_address(addr + offset, bytes);
            }
            conn.send_payload_flush_non_blocking_from_address((uint32_t)hdr, sizeof(PACKET_HEADER_TYPE));
        };
        send(fabric.get_forward_connection(), fwd, 2);
        send(fabric.get_backward_connection(), bwd, 1);
        noc_async_writes_flushed();
    };

    const auto progress = get_semaphore(4);
    uint32_t seen = 0;
    for (uint32_t epoch = 0; epoch < TOKENS; epoch += EPOCH) {
        auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(READY));
        noc_semaphore_wait_min(ready, WORKERS);
        if (ready[0] > WORKERS) {
            break;
        }
        noc_semaphore_set(ready, 0);
        // No remote writes to a worker until every rank's sender has seen
        // all its workers finish using the preceding epoch's IDs.
        broadcast(sender, 0, 0, entry);
        auto arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(entry);
        noc_semaphore_wait(arrived, 3);
        noc_semaphore_set(arrived, 0);
        for (uint32_t i = 0; i < WORKERS; ++i) {
            if (i % SHARDS >= QUERIES) {
                continue;
            }
            const auto xy = get_arg_val<uint32_t>(3 + i);
            noc_async_read(get_noc_addr(xy >> 16, xy & 65535, addr), addr, block);
            noc_async_read_barrier();
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(DELIVERED)), 1);
            for (uint32_t off = 0; off < block; off += chunk) {
                const auto n = off + chunk <= block ? chunk : block - off;
                broadcast(xy, off, n, off + n == block ? get_semaphore(DELIVERED) : 0);
            }
            // Bound a sender to 128KiB of skew. Keep this counter monotone
            // so a fast next window can never have its signal reset.
            if ((i + 1) % 4 == 0 && i + 1 < WORKERS) {
                broadcast(sender, 0, 0, progress);
                seen += 3;
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(progress), seen);
            }
        }
        noc_async_atomic_barrier();
    }
    fabric.close();
}
