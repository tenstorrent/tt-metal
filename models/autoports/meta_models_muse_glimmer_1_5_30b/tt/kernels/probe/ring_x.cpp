// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Ring exchange probe, one lane core = one ethernet link in both directions. Per iteration the lane multicasts NPKT
// packets of BYTES to its `up` chips and its `dn` chips (up + dn = 3: every other chip once), into slot `me` of the
// receivers, the last packet with an atomic increment; then it waits for the 3 peers' increments. Iterations are
// therefore whole exchanges back to back.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

using Hdr = tt::tt_fabric::LowLatencyPacketHeader;
constexpr uint32_t NHDR = 4;
struct Dir {
    tt::tt_fabric::WorkerToFabricEdmSender conn;
    volatile tt_l1_ptr Hdr* h[NHDR];
    uint32_t range, next = 0;
};

void kernel_main() {
    using namespace tt::tt_fabric;
    size_t a = 0;
    const uint32_t base = get_arg_val<uint32_t>(a++);  // shard: 64 words of 16 B, then 4 slots
    const uint32_t slot_bytes = get_arg_val<uint32_t>(a++);
    const uint32_t me = get_arg_val<uint32_t>(a++);
    const uint32_t up = get_arg_val<uint32_t>(a++);
    const uint32_t dn = get_arg_val<uint32_t>(a++);
    const uint32_t x = get_arg_val<uint32_t>(a++);
    const uint32_t y = get_arg_val<uint32_t>(a++);
    const uint32_t npkt = get_arg_val<uint32_t>(a++);
    const uint32_t bytes = get_arg_val<uint32_t>(a++);
    const uint32_t iters = get_arg_val<uint32_t>(a++);
    auto word = [&](uint32_t i) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + 16 * i); };
    const uint32_t slot = base + 1024 + me * slot_bytes;
    Dir d[2];
    d[0].range = up;
    d[1].range = dn;
    for (auto& q : d) {
        q.conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    }
    for (auto& q : d) {
        q.conn.open();
        for (auto& h : q.h) {
            h = reinterpret_cast<volatile tt_l1_ptr Hdr*>(PacketHeaderPool::allocate_header());
            h->to_chip_multicast(MulticastRoutingCommandHeader{1, static_cast<uint8_t>(q.range)});
        }
    }
    uint64_t t0 = 0;
    for (uint32_t it = 1; it <= iters + 1; it++) {
        if (it == 2) {
            t0 = get_timestamp();  // iteration 1 aligns the chips
        }
        for (uint32_t p = 0; p < npkt; p++) {
            const uint32_t src = slot + p * bytes;
            for (auto& q : d) {
                if (q.next == NHDR) {
                    noc_async_writes_flushed();
                    q.next = 0;
                }
                auto* h = q.h[q.next++];
                if (p + 1 == npkt) {
                    h->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{
                            safe_get_noc_addr(x, y, src, 0), safe_get_noc_addr(x, y, base + 16 * me, 0), 1, true},
                        bytes);
                } else {
                    h->to_noc_unicast_write(NocUnicastCommandHeader{safe_get_noc_addr(x, y, src, 0)}, bytes);
                }
                q.conn.wait_for_empty_write_slot();
                q.conn.send_payload_without_header_non_blocking_from_address(src, bytes);
                q.conn.send_payload_flush_non_blocking_from_address(
                    reinterpret_cast<uint32_t>(h), sizeof(Hdr));
            }
        }
        for (uint32_t s = 0; s < 4; s++) {
            if (s != me) {
                do {
                    invalidate_l1_cache();
                } while (*word(s) < it);
            }
        }
    }
    const uint64_t t1 = get_timestamp();
    *word(8) = static_cast<uint32_t>(t1 - t0);
    for (auto& q : d) {
        while (q.conn.get_num_free_write_slots() != q.conn.num_buffers_per_channel) {
        }
        q.conn.close();
    }
    noc_async_full_barrier();
}
