// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Saturn worker->router sender (owner decision R14). Stands in for WorkerToFabricEdmSender on Saturn (AllToAll) builds:
// nothing is opened, closed or handshaken, and there are no stream-register credits or inline writes. Every sender DM
// has a dedicated queue at its module's router; the addresses come from the host-filled record at
// MEM_T6_NEO_WORKER_CONN_BASE(risc id).
//
// Publish: write the header into the next dedicated slot, wait for the write to land, then NoC-atomic-increment this
// sender's publish counter in router L1. Slot return: the router NoC-atomic-increments the record's free_slots.
//
// The count of published headers lives in the record (SaturnWorkerConnectionL1::published), not in this object, so
// every sender on a DM -- any number of these objects and the header-less a2a API -- shares one slot sequence.
//
// publish() is the one way a request reaches the router, whichever API built it. A request is a header only: the router
// reads any payload from this core's L1 (src_l1_address) and turns the request into DMA descriptors.
//
// Transaction ids (one rule for every caller). Every request carries a transaction id, passed to publish(). For a
// request with a payload, the router decrements that id's counter in this DM's bank (MEM_FABRIC_TXN_COUNTERS_BASE) once
// per remote destination as it finishes reading the source; a header-only request reads nothing and owes nothing.
// - A caller that tracks its own source reads passes its own id, below kOwnTransactionId (FabricDataflowBuffer's ids).
// - A call that has no transaction-id parameter (the a2a, linear and mesh fabric APIs) uses kOwnTransactionId: it arms
//   the counter with arm_own_transaction() before its first publish and calls wait_own_transaction() before it
//   returns, so its source may be reused on return.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/debug/assert.h"
#include "internal/hw_thread.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_utils.hpp"
#include "hostdev/saturn_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/saturn/router_types.hpp"

static_assert(sizeof(tt::tt_fabric::saturn::SaturnWorkerConnectionL1) == MEM_T6_NEO_WORKER_CONN_STRIDE);
static_assert(MEM_FABRIC_MAX_TRANSACTION_IDS == tt::tt_fabric::saturn::kMaxTransactionIds);

namespace tt::tt_fabric::saturn {

// This sender DM's connection record, through the uncached alias: the router updates free_slots over NoC.
FORCE_INLINE volatile tt_l1_ptr SaturnWorkerConnectionL1* worker_connection_record() {
    return reinterpret_cast<volatile tt_l1_ptr SaturnWorkerConnectionL1*>(
        MEM_T6_NEO_WORKER_CONN_BASE(internal_::read_hw_thread_idx()) + MEM_L1_UNCACHED_BASE);
}

class SaturnWorkerSender {
public:
    // The transaction id of calls that have no transaction-id parameter: the last id of the bank. Caller-owned ids
    // (FabricDataflowBuffer) are the ones below it.
    static constexpr uint8_t kOwnTransactionId = kMaxTransactionIds - 1;

    // Kept under the WorkerToFabricEdmSender name so callers' slot-size checks read the same.
    uint32_t buffer_size_bytes = 0;
    // The direction (eth_chan_directions: EAST, WEST, NORTH, SOUTH) the linear API's hop counts walk when this sender
    // is its client_interface. A push-fabric worker picks a direction by which connection it sends on; every Saturn
    // sender DM has one router queue, so the direction is a property of the sender object instead. Unused by the mesh,
    // a2a and Fabric (fabric_pull.hpp) APIs, which name their destinations directly.
    uint8_t direction = 0;

    void init_from_connection_record(uint8_t route_direction = 0) {
        direction = route_direction;
        conn_ = worker_connection_record();
        ASSERT(conn_->valid == kSaturnWorkerConnectionValid);
        router_noc_x_ = conn_->router_noc_x;
        router_noc_y_ = conn_->router_noc_y;
        slot_base_ = conn_->slot_base;
        num_slots_ = conn_->num_slots;
        publish_counter_ = conn_->publish_counter;
        buffer_size_bytes = conn_->slot_size;
        ASSERT(num_slots_ > 0);
    }

    void wait_for_empty_write_slot() const {
        // free_slots only grows (router atomics); unsigned difference survives wrap.
        const uint32_t published = conn_->published;
        while (published - conn_->free_slots >= num_slots_) {
        }
    }

    template <typename HeaderT, bool posted = false>
    void send_header_only_non_blocking_from_address(
        uintptr_t header_source_l1_addr, uint8_t noc = get_fabric_worker_noc()) {
        ASSERT(sizeof(HeaderT) <= buffer_size_bytes);
        const uint32_t published = conn_->published;
        const uint32_t slot = slot_base_ + (published % num_slots_) * buffer_size_bytes;
        Noc noc_api(noc);
        noc_api.async_write(
            CoreLocalMem<uint8_t, uintptr_t>(header_source_l1_addr),
            UnicastEndpoint{},
            sizeof(HeaderT),
            {},
            {.noc_x = router_noc_x_, .noc_y = router_noc_y_, .addr = slot});
        // The router may read the slot as soon as the counter moves, so the header must have landed first.
        noc_api.async_write_barrier();
        noc_semaphore_inc(get_noc_addr(router_noc_x_, router_noc_y_, publish_counter_, noc), 1, noc);
        conn_->published = published + 1;
    }

    // Publishes `header` as a request to the nodes in `remote_peers` (never this core's own node: the router does not
    // send to it), with its payload (if any) at src_l1_address in this core's L1, counted under transaction_id. The
    // command fields are the caller's. Returns once the header has landed in the router's slot, so the caller may
    // rewrite it. The header may be addressed through the uncached L1 alias.
    void publish(
        volatile tt_l1_ptr tt::tt_fabric::SaturnPacketHeader* header,
        uint32_t remote_peers,
        uint32_t src_l1_address,
        uint8_t transaction_id,
        uint8_t noc = get_fabric_worker_noc()) {
        ASSERT(transaction_id < kMaxTransactionIds);
        header->peer_mask = remote_peers;
        header->src_l1_address = src_l1_address;
        header->transaction_id = transaction_id;
        header->src_noc_x = my_x[noc_index];
        header->src_noc_y = my_y[noc_index];
        uintptr_t header_l1_addr = reinterpret_cast<uintptr_t>(header);
        if (header_l1_addr >= MEM_L1_UNCACHED_BASE) {
            // The NoC reads the header through the cached address.
            header_l1_addr -= MEM_L1_UNCACHED_BASE;
        }
        wait_for_empty_write_slot();
        send_header_only_non_blocking_from_address<tt::tt_fabric::SaturnPacketHeader>(header_l1_addr, noc);
    }

    // kOwnTransactionId: the number of source reads the coming requests owe. Set before the first of them is published,
    // since the router may decrement as soon as it has one.
    static void arm_own_transaction(uint32_t num_source_reads) {
        volatile tt_l1_ptr uint32_t* counter = own_transaction_counter();
        ASSERT(*counter == 0);
        *counter = num_source_reads;
    }

    // Waits until the router has read every source armed under kOwnTransactionId.
    static void wait_own_transaction() {
        volatile tt_l1_ptr uint32_t* counter = own_transaction_counter();
        while (*counter != 0) {
            invalidate_l1_cache();
        }
    }

private:
    static volatile tt_l1_ptr uint32_t* own_transaction_counter() {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            MEM_FABRIC_TXN_COUNTERS_BASE(internal_::read_hw_thread_idx()) +
            kOwnTransactionId * MEM_FABRIC_TXN_COUNTER_BYTES + MEM_L1_UNCACHED_BASE);
    }

    volatile tt_l1_ptr SaturnWorkerConnectionL1* conn_ = nullptr;
    uint32_t router_noc_x_ = 0;
    uint32_t router_noc_y_ = 0;
    uint32_t slot_base_ = 0;
    uint32_t num_slots_ = 0;
    uint32_t publish_counter_ = 0;
};

}  // namespace tt::tt_fabric::saturn
