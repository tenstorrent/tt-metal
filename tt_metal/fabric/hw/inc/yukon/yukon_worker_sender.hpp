// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Yukon worker->router sender (owner decision R14). Stands in for WorkerToFabricEdmSender on Yukon (AllToAll) builds:
// nothing is opened, closed or handshaken, and there are no stream-register credits or inline writes. Every sender DM
// has a dedicated queue at its module's router; the addresses come from the host-filled record at
// MEM_T6_NEO_WORKER_CONN_BASE(risc id).
//
// Publish: write the header into the next dedicated slot, wait for the write to land, then NoC-atomic-increment this
// sender's publish counter in router L1. Slot return: the router NoC-atomic-increments the record's free_slots.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/fabric_dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/debug/assert.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_utils.hpp"
#include "tt_metal/fabric/hw/inc/yukon/router_types.hpp"

static_assert(sizeof(tt::tt_fabric::yukon::YukonWorkerConnectionL1) == MEM_T6_NEO_WORKER_CONN_STRIDE);

namespace tt::tt_fabric::yukon {

class YukonWorkerSender {
public:
    // Kept under the WorkerToFabricEdmSender name so callers' slot-size checks read the same.
    uint32_t buffer_size_bytes = 0;

    void init_from_connection_record() {
        conn_ = reinterpret_cast<volatile tt_l1_ptr YukonWorkerConnectionL1*>(
            MEM_T6_NEO_WORKER_CONN_BASE(read_hartid()) + MEM_L1_UNCACHED_BASE);
        ASSERT(conn_->valid == kYukonWorkerConnectionValid);
        router_noc_x_ = conn_->router_noc_x;
        router_noc_y_ = conn_->router_noc_y;
        slot_base_ = conn_->slot_base;
        num_slots_ = conn_->num_slots;
        publish_counter_ = conn_->publish_counter;
        buffer_size_bytes = conn_->slot_size;
        ASSERT(num_slots_ > 0);
        sent_ = 0;
    }

    void wait_for_empty_write_slot() const {
        // free_slots only grows (router atomics); unsigned difference survives wrap.
        while (sent_ - conn_->free_slots >= num_slots_) {
        }
    }

    template <typename HeaderT, bool posted = false>
    void send_header_only_non_blocking_from_address(
        uintptr_t header_source_l1_addr, uint8_t noc = get_fabric_worker_noc()) {
        ASSERT(sizeof(HeaderT) <= buffer_size_bytes);
        const uint32_t slot = slot_base_ + (sent_ % num_slots_) * buffer_size_bytes;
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
        sent_++;
    }

private:
    volatile tt_l1_ptr YukonWorkerConnectionL1* conn_ = nullptr;
    uint32_t router_noc_x_ = 0;
    uint32_t router_noc_y_ = 0;
    uint32_t slot_base_ = 0;
    uint32_t num_slots_ = 0;
    uint32_t publish_counter_ = 0;
    uint32_t sent_ = 0;
};

}  // namespace tt::tt_fabric::yukon
