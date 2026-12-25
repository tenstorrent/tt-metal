// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Link rate probe: one worker owns NDIR fabric connections and streams NPKT packets of BYTES over each (line multicast
// over `range` chips), into a window of WIN packets on the same core of the receivers; GRP: every GRP-th packet is a
// fused write + atomic increment. Ends when every packet addressed to this core has landed.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
using Hdr = tt::tt_fabric::LowLatencyPacketHeader;
constexpr uint32_t NDIR = get_compile_time_arg_val(0), NPKT = get_compile_time_arg_val(1);
constexpr uint32_t BYTES = get_compile_time_arg_val(2), GRP = get_compile_time_arg_val(3);
constexpr bool FLUSH = get_compile_time_arg_val(4);
constexpr uint32_t WIN = 4, NHDR = 4;
void kernel_main() {
    using namespace tt::tt_fabric;
    size_t a = 0;
    const uint32_t base = get_arg_val<uint32_t>(a++), x = get_arg_val<uint32_t>(a++), y = get_arg_val<uint32_t>(a++);
    const uint32_t expect = get_arg_val<uint32_t>(a++);
    uint32_t range[NDIR];
    for (auto& r : range) r = get_arg_val<uint32_t>(a++);
    WorkerToFabricEdmSender c[NDIR];
    volatile tt_l1_ptr Hdr* h[NDIR][NHDR];
    for (auto& q : c) q = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    for (uint32_t d = 0; d < NDIR; d++) {
        c[d].open();
        for (auto& p : h[d]) {
            p = reinterpret_cast<volatile tt_l1_ptr Hdr*>(PacketHeaderPool::allocate_header());
            p->to_chip_multicast(MulticastRoutingCommandHeader{1, static_cast<uint8_t>(range[d])});
        }
    }
    auto* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    auto* res = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + 64);
    uint64_t t0 = 0;
    for (uint32_t it = 0; it < 2; it++) {  // round 0 aligns the chips and fills the caches
        t0 = get_timestamp();
        for (uint32_t p = 0; p < NPKT; p++) {
            for (uint32_t d = 0; d < NDIR; d++) {
                auto* q = h[d][p % NHDR];
                if (d == 0 && p % NHDR == 0) noc_async_writes_flushed();
                const uint32_t dst = base + 1024 + (WIN + d * WIN + p % WIN) * BYTES;
                const uint64_t da = safe_get_noc_addr(x, y, dst, 0);
                if ((p + 1) % GRP == 0)
                    q->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{da, safe_get_noc_addr(x, y, base, 0), 1, FLUSH}, BYTES);
                else
                    q->to_noc_unicast_write(NocUnicastCommandHeader{da}, BYTES);
                c[d].wait_for_empty_write_slot();
                c[d].send_payload_without_header_non_blocking_from_address(base + 1024 + (p % WIN) * BYTES, BYTES);
                c[d].send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(q), sizeof(Hdr));
            }
        }
        do { invalidate_l1_cache(); } while (*cnt < (it + 1) * expect);
    }
    res[0] = static_cast<uint32_t>(get_timestamp() - t0);
    for (auto& q : c) {
        while (q.get_num_free_write_slots() != q.num_buffers_per_channel) {}
        q.close();
    }
    noc_async_full_barrier();
}
