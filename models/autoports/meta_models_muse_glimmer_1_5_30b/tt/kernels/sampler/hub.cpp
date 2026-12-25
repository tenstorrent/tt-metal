// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Collects the rows' candidates, sends them to the three other chips in one packet, hands every owner the four lists.
// A peer can be one run ahead, never two (it needs our packet to go on): two buffers, by the parity of the run.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "common.hpp"

using Hdr = tt::tt_fabric::LowLatencyPacketHeader;

static void wait_for(uint32_t address, uint32_t n) {
    auto* w = sampler::at(address);
    do {
        invalidate_l1_cache();
    } while (int32_t(*w - n) < 0);
}

void kernel_main() {
    using namespace tt::tt_fabric;
    using namespace sampler;
    const uint64_t t0 = get_timestamp();
    size_t a = 0;
    const uint32_t scratch = get_arg_val<uint32_t>(a++), rows = get_arg_val<uint32_t>(a++), me = get_arg_val<uint32_t>(a++);
    const uint32_t x = get_arg_val<uint32_t>(a++), y = get_arg_val<uint32_t>(a++), owner_lists = get_arg_val<uint32_t>(a++);
    const uint32_t owner = get_arg_val<uint32_t>(a++);
    const uint32_t owners = get_arg_addr(a);
    a += 2 * rows;
    struct Dir {
        WorkerToFabricEdmSender conn;
        volatile tt_l1_ptr Hdr* h;
    } d[2];
    for (auto& q : d) {
        q.conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    }
    for (uint32_t i = 0; i < 2; i++) {
        d[i].conn.open();
        d[i].h = reinterpret_cast<volatile tt_l1_ptr Hdr*>(PacketHeaderPool::allocate_header());
        d[i].h->to_chip_multicast(MulticastRoutingCommandHeader{1, static_cast<uint8_t>(i == 0 ? 2 : 1)});
    }
    invalidate_l1_cache();
    const uint32_t run = *at(scratch + SEQ) + 1, bytes = rows * LIST, packets = scratch + DATA + (run & 1) * 4 * bytes;
    *at(scratch + SEQ) = run;

    wait_for(scratch + ARRIVED, rows);
    *at(scratch + ARRIVED) = 0;
    const uint64_t t1 = get_timestamp();
    const uint32_t mine = packets + me * bytes;
    for (auto& q : d) {
        q.h->to_noc_fused_unicast_write_atomic_inc(
            NocUnicastAtomicIncFusedCommandHeader{
                safe_get_noc_addr(x, y, mine, 0), safe_get_noc_addr(x, y, scratch + CHIP + 16 * me, 0), 1, true},
            bytes);
        q.conn.wait_for_empty_write_slot();
        q.conn.send_payload_without_header_non_blocking_from_address(mine, bytes);
        q.conn.send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(q.h), sizeof(Hdr));
    }
    for (uint32_t c = 0; c < 4; c++) {
        if (c != me) {
            wait_for(scratch + CHIP + 16 * c, run);
        }
    }
    const uint64_t t2 = get_timestamp();
    for (uint32_t r = 0; r < rows; r++) {
        const uint32_t ox = at(owners)[2 * r], oy = at(owners)[2 * r + 1];
        for (uint32_t c = 0; c < 4; c++) {
            noc_async_write(packets + c * bytes + r * LIST, get_noc_addr(ox, oy, owner_lists + c * LIST), LIST);
        }
    }
    noc_async_writes_flushed();  // an increment leaves by another command buffer and would overtake a write
    for (uint32_t r = 0; r < rows; r++) {
        noc_semaphore_inc(get_noc_addr(at(owners)[2 * r], at(owners)[2 * r + 1], owner + LISTS), 1);
    }
    wait_for(scratch + TOKENS, rows);
    *at(scratch + TOKENS) = 0;
    const uint64_t t3 = get_timestamp();
    for (auto& q : d) {
        q.conn.close();
    }
    noc_async_full_barrier();
    const uint32_t times[4] = {uint32_t(t1 - t0), uint32_t(t2 - t0), uint32_t(t3 - t0), uint32_t(get_timestamp() - t0)};
    for (uint32_t i = 0; i < 4; i++) *at(scratch + TIMES + 4 * i) = times[i];
}
