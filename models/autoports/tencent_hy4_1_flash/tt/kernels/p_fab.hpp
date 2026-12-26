// Prefill: fabric sends on the 1x4 ring as in fab_ring.hpp, with PF_HDR headers per direction in this core's own L1, so that a send
// waits for the packet PF_HDR before it and not for a flush every second packet.
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
namespace pf {
using Hdr = tt::tt_fabric::LowLatencyPacketHeader;
constexpr uint32_t PF_HDR = 8, HDR_BYTES = (sizeof(Hdr) + 63) / 64 * 64;
struct Dir {
    tt::tt_fabric::WorkerToFabricEdmSender conn;
    uint32_t at, mark[PF_HDR], next = 0;
    void open(size_t& a, uint32_t headers) {
        conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
        conn.open();
        at = headers;
        for (uint32_t i = 0; i < PF_HDR; ++i) mark[i] = noc_nonposted_writes_num_issued[noc_index];
    }
    FORCE_INLINE void send(uint32_t src, uint32_t len, uint32_t x, uint32_t y, uint32_t dst, uint32_t cnt, uint32_t range, uint32_t start = 1, bool signal = true) {
        while ((int32_t)(NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_REQ_SENT) - mark[next]) < 0);
        volatile tt_l1_ptr Hdr* p = reinterpret_cast<volatile tt_l1_ptr Hdr*>(at + next * HDR_BYTES);
        p->to_chip_multicast(tt::tt_fabric::MulticastRoutingCommandHeader{(uint8_t)start, (uint8_t)range});
        if (signal) {  // +1 behind everything this lane has sent before: the router waits for its writes, so not with every packet
            p->to_noc_fused_unicast_write_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{safe_get_noc_addr(x, y, dst, 0), safe_get_noc_addr(x, y, cnt, 0), 1, true}, len);
        } else {
            p->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{safe_get_noc_addr(x, y, dst, 0)}, len);
        }
        conn.wait_for_empty_write_slot();
        conn.send_payload_without_header_non_blocking_from_address(src, len);
        conn.send_payload_flush_non_blocking_from_address((uint32_t)p, sizeof(Hdr));
        mark[next] = noc_nonposted_writes_num_issued[noc_index];
        next = (next + 1) % PF_HDR;
    }
    void close() {
        while (conn.get_num_free_write_slots() != conn.num_buffers_per_channel) {}
        conn.close();
    }
};
}  // namespace pf
