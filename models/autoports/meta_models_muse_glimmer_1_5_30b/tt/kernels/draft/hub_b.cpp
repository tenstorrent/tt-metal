// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Fabric hub BRISC: one ethernet link in both directions. For every all-reduce it forwards the partials of its 13 stream
// cores, one packet each (32 rows: two), to the same stream core on the three other chips (`up` chips one way, `dn` the other). Hub 0 then exchanges the
// rows' best candidates (one packet) and hands every row's owner the four chips' lists.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/common.hpp"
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
    const uint32_t up = get_arg_val<uint32_t>(a++), dn = get_arg_val<uint32_t>(a++), x = get_arg_val<uint32_t>(a++), y = get_arg_val<uint32_t>(a++);
    const uint32_t lists = get_arg_val<uint32_t>(a++), xy = a;  // hub 0: exchanges the lists; NoC (x, y) of the producers
    a += 2 * NP;
    const uint32_t owners = a;
    a += 2 * ROWS;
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
    const uint32_t launch = d::launch();
    uint32_t g = d::counted(launch, d::NAR_B, 1);
    constexpr uint32_t sync = SYNC;
    // this launch's landing buffers are mine now; send no data before every peer says the same
    for (auto& q : dirs) {
        auto* h = header(q);
        h->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(x, y, sync + 16 * d::F_READY, 0), 1});
        q.conn.wait_for_empty_write_slot();
        q.conn.send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(h), sizeof(Hdr));
    }
    d::wait_ge(d::F_READY, 3 * launch);
    const uint32_t in = d::addr(d::HUBIN), land = d::addr(d::LAND);
    constexpr uint32_t BYTES = 8 * d::TB16, FIRST = d::TWO ? BYTES / 2 : 0, LAST = BYTES - FIRST;
    for (uint32_t it = 0; it < d::NAR; ++it) {
        const uint32_t gen = g & 1;
        ++g;
        const uint32_t dst = land + (gen * 32 + CHIP * 8) * d::TB16;
        for (uint32_t todo = (1u << NP) - 1; todo;) {
            invalidate_l1_cache();
            for (uint32_t p = 0; p < NP; ++p) {
                if (!(todo >> p & 1) || static_cast<int32_t>(*d::word(d::F_PROD + p) - g) < 0) {
                    continue;
                }
                todo &= ~(1u << p);
                const uint32_t src = in + (gen * NP + p) * BYTES;
                const uint32_t px = get_arg_val<uint32_t>(xy + 2 * p), py = get_arg_val<uint32_t>(xy + 2 * p + 1);
                for (auto& q : dirs) {
                    if constexpr (FIRST > 0) {
                        auto* h = header(q);
                        h->to_noc_unicast_write(NocUnicastCommandHeader{safe_get_noc_addr(px, py, dst, 0)}, FIRST);
                        q.conn.wait_for_empty_write_slot();
                        q.conn.send_payload_without_header_non_blocking_from_address(src, FIRST);
                        q.conn.send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(h), sizeof(Hdr));
                    }
                    auto* h = header(q);
                    h->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{
                            safe_get_noc_addr(px, py, dst + FIRST, 0),
                            safe_get_noc_addr(px, py, sync + 16 * (d::F_LAND + CHIP), 0), 1, true},
                        LAST);
                    q.conn.wait_for_empty_write_slot();
                    q.conn.send_payload_without_header_non_blocking_from_address(src + FIRST, LAST);
                    q.conn.send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(h), sizeof(Hdr));
                }
            }
        }
    }
    if constexpr (HEAD) {
        if (lists) {  // [4 chips][ROWS][16 x (key, id)] at LISTS; the owners write this chip's part
            for (uint32_t r = 0; r < ROWS; ++r) {
                d::wait_ge(d::F_LIST + r, launch);
            }
            constexpr uint32_t LEN = ROWS * d::LIST_B;
            const uint32_t base = d::addr(0), mine = base + CHIP * LEN;
            for (auto& q : dirs) {
                auto* h = header(q);
                h->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{safe_get_noc_addr(x, y, mine, 0), safe_get_noc_addr(x, y, sync + 16 * (d::F_PEER + CHIP), 0), 1, true}, LEN);
                q.conn.wait_for_empty_write_slot();
                q.conn.send_payload_without_header_non_blocking_from_address(mine, LEN);
                q.conn.send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(h), sizeof(Hdr));
            }
            for (uint32_t c = 0; c < 4; ++c) {
                if (c != CHIP) {
                    d::wait_ge(d::F_PEER + c, launch);
                }
            }
            for (uint32_t r = 0; r < ROWS; ++r) {
                const uint32_t ox = get_arg_val<uint32_t>(owners + 2 * r), oy = get_arg_val<uint32_t>(owners + 2 * r + 1);
                for (uint32_t c = 0; c < 4; ++c) {
                    noc_async_write(base + c * LEN + r * d::LIST_B, get_noc_addr(ox, oy, base + d::own(r) + d::OWN_LISTS + c * d::LIST_B), d::LIST_B);
                }
                if (d::own_last(r)) {
                    d::flag(ox, oy, d::F_LIST, launch);
                }
            }
        }
    }
    for (auto& q : dirs) {
        while (q.conn.get_num_free_write_slots() != q.conn.num_buffers_per_channel) {
        }
        q.conn.close();
    }
    noc_async_full_barrier();
}
