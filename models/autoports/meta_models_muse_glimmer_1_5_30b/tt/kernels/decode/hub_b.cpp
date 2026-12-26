// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Fabric hub BRISC: one ethernet link in both directions. For every all-reduce it forwards the partials of its 13 stream
// cores, one packet each (32 rows: two, of 8 KB), to the same stream core on the three other chips (`up` chips one way, `dn` the other).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/common.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

using Hdr = tt::tt_fabric::LowLatencyPacketHeader;
constexpr uint32_t NHDR = 4, NP = 13;
struct Dir {
    tt::tt_fabric::WorkerToFabricEdmSender conn;
    volatile tt_l1_ptr Hdr* h[NHDR];
    uint32_t next = 0;
};

void kernel_main() {
    using namespace tt::tt_fabric;
    size_t a = 0;
    const uint32_t sync = get_arg_val<uint32_t>(a++), up = get_arg_val<uint32_t>(a++), dn = get_arg_val<uint32_t>(a++);
    const uint32_t x = get_arg_val<uint32_t>(a++), y = get_arg_val<uint32_t>(a++), n_ar = get_arg_val<uint32_t>(a++);
    const uint32_t xy = a;  // NoC (x, y) of the producers
    a += 2 * NP;
    Dir dirs[2];
    for (auto& q : dirs) {
        q.conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    }
    for (uint32_t i = 0; i < 2; ++i) {
        dirs[i].conn.open();
        for (auto& h : dirs[i].h) {
            h = reinterpret_cast<volatile tt_l1_ptr Hdr*>(PacketHeaderPool::allocate_header());
            h->to_chip_multicast(MulticastRoutingCommandHeader{1, static_cast<uint8_t>(i ? dn : up)});
        }
    }
    auto header = [&](Dir& q) {
        if (q.next == NHDR) {
            noc_async_writes_flushed();
            q.next = 0;
        }
        return q.h[q.next++];
    };
    volatile tt_l1_ptr uint32_t* st = d::word(sync, d::STATE);
    uint32_t g = st[0];
    const uint32_t launch = ++st[4];
    // this launch's landing buffers are mine now; send no data before every peer says the same
    for (auto& q : dirs) {
        auto* h = header(q);
        h->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(x, y, sync + 16 * d::F_READY, 0), 1});
        q.conn.wait_for_empty_write_slot();
        q.conn.send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(h), sizeof(Hdr));
    }
    d::wait_ge(d::word(sync, d::F_READY), 3 * launch);
    const uint32_t in = get_write_ptr(d::HUBIN), land = get_write_ptr(d::LAND);
    constexpr uint32_t BYTES = 8 * d::TB16, PACKETS = d::TWO ? 2 : 1, LEN = BYTES / PACKETS;
    for (uint32_t it = 0; it < n_ar; ++it) {
        const uint32_t gen = g & 1;
        ++g;
        const uint32_t dst = land + (gen * 32 + CHIP * 8) * d::TB16;
        for (uint32_t todo = (1u << NP) - 1; todo;) {
            invalidate_l1_cache();
            for (uint32_t p = 0; p < NP; ++p) {
                if (!(todo >> p & 1) || static_cast<int32_t>(*d::word(sync, d::F_PROD + p) - g) < 0) {
                    continue;
                }
                todo &= ~(1u << p);
                const uint32_t src = in + (gen * NP + p) * BYTES;
                const uint32_t px = get_arg_val<uint32_t>(xy + 2 * p), py = get_arg_val<uint32_t>(xy + 2 * p + 1);
                for (uint32_t k = 0; k < 2 * PACKETS; ++k) {
                    auto& q = dirs[k % 2];
                    const uint32_t o = k / 2 * LEN;
                    auto* h = header(q);
                    h->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{
                            safe_get_noc_addr(px, py, dst + o, 0),
                            safe_get_noc_addr(px, py, sync + 16 * (d::F_LAND + CHIP), 0), 1, true},
                        LEN);
                    q.conn.wait_for_empty_write_slot();
                    q.conn.send_payload_without_header_non_blocking_from_address(src + o, LEN);
                    q.conn.send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(h), sizeof(Hdr));
                }
            }
        }
    }
    st[0] = g;
    for (auto& q : dirs) {
        while (q.conn.get_num_free_write_slots() != q.conn.num_buffers_per_channel) {
        }
        q.conn.close();
    }
    noc_async_full_barrier();
}
