// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// TT-sim test worker for the Yukon router. Publishes one NOC_UNICAST_WRITE request header into its inbound slot on its
// module's router (protocol: yukon_fabric_router.cpp), waits for the router to return the transaction credit, then
// raises the teardown flag on every listed router DE.
//
// Runtime args (positional varargs):
//   0,1: router noc x, y           2: this worker's first inbound slot L1 address (router)
//   3: slots_per_worker            4: this worker's published counter L1 address (router)
//   5: slot-free counter (local)   6: transaction counter base (local)
//   7: header scratch (local)      8: payload source L1 (local)        9: payload size bytes
//   10,11: destination noc x, y    12: destination L1                  13: peer mask
//   14: teardown flag L1 address   15: number of DEs to tear down      16..: (noc x, noc y) per DE

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "fabric/fabric_edm_packet_header.hpp"

using tt::tt_fabric::YukonPacketHeader;

void kernel_main() {
    uint32_t i = 0;
    const uint32_t router_x = get_arg_val<uint32_t>(i++);
    const uint32_t router_y = get_arg_val<uint32_t>(i++);
    const uint32_t first_slot_addr = get_arg_val<uint32_t>(i++);
    const uint32_t slots_per_worker = get_arg_val<uint32_t>(i++);
    const uint32_t published_addr = get_arg_val<uint32_t>(i++);
    const uint32_t slot_free_addr = get_arg_val<uint32_t>(i++);
    const uint32_t txn_counter_base = get_arg_val<uint32_t>(i++);
    const uint32_t header_addr = get_arg_val<uint32_t>(i++);
    const uint32_t src_addr = get_arg_val<uint32_t>(i++);
    const uint32_t size_bytes = get_arg_val<uint32_t>(i++);
    const uint32_t dst_x = get_arg_val<uint32_t>(i++);
    const uint32_t dst_y = get_arg_val<uint32_t>(i++);
    const uint32_t dst_l1 = get_arg_val<uint32_t>(i++);
    const uint32_t peer_mask = get_arg_val<uint32_t>(i++);
    const uint32_t teardown_addr = get_arg_val<uint32_t>(i++);
    const uint32_t num_des = get_arg_val<uint32_t>(i++);

    auto* slot_free = reinterpret_cast<volatile uint32_t*>(slot_free_addr + MEM_L1_UNCACHED_BASE);
    auto* txn_counters = reinterpret_cast<volatile uint32_t*>(txn_counter_base + MEM_L1_UNCACHED_BASE);
    auto* hdr = reinterpret_cast<volatile YukonPacketHeader*>(header_addr + MEM_L1_UNCACHED_BASE);

    constexpr uint8_t kTxn = 0;
    const uint32_t remote_peers = __builtin_popcount(peer_mask);  // test passes a mask without the local node
    txn_counters[kTxn] = remote_peers;

    for (uint32_t b = 0; b < sizeof(YukonPacketHeader); b++) {
        reinterpret_cast<volatile uint8_t*>(hdr)[b] = 0;
    }
    hdr->noc_send_type = tt::tt_fabric::NOC_UNICAST_WRITE;
    hdr->command_fields.unicast_write.noc_address = NOC_XY_ADDR(dst_x, dst_y, dst_l1);
    hdr->payload_size_bytes = static_cast<uint16_t>(size_bytes);
    hdr->peer_mask = peer_mask;
    hdr->src_l1_address = src_addr;
    hdr->transaction_id = kTxn;
    hdr->src_noc_x = static_cast<uint8_t>(my_x[noc_index]);
    hdr->src_noc_y = static_cast<uint8_t>(my_y[noc_index]);

    // One slot is free at start (sent 0 of slots_per_worker), so no slot-free wait for the first request.
    (void)slots_per_worker;
    (void)slot_free;
    noc_async_write(header_addr, get_noc_addr(router_x, router_y, first_slot_addr), sizeof(YukonPacketHeader));
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(router_x, router_y, published_addr), 1);
    noc_async_atomic_barrier();

    while (txn_counters[kTxn] != 0) {
    }

    for (uint32_t d = 0; d < num_des; d++) {
        const uint32_t x = get_arg_val<uint32_t>(i++);
        const uint32_t y = get_arg_val<uint32_t>(i++);
        // Atomic, not an inline write: TT-sim does not support NoC inline writes.
        noc_semaphore_inc(get_noc_addr(x, y, teardown_addr), 1);
    }
    noc_async_atomic_barrier();
}
