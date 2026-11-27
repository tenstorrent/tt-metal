// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Port sender (BRISC / NoC1), one per (direction, link), on its own fabric connection to the neighbour in that
// direction. Ready fence: one header-only inc to the neighbour's opposite port (this chip has started the call, so
// its landing buffers are free), then wait for the neighbour's ready before the first data packet. Each entry the
// port reader stages goes to the same A cell on the neighbour, the last packet fused with an inc of that cell's
// arrival counter for (part, direction).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

using namespace tt::tt_fabric;

namespace {

inline void route_to(volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint16_t chip_id, uint16_t mesh_id) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0)) || defined(EMULE_FABRIC_2D)
    (void)fabric_set_unicast_route(hdr, chip_id, mesh_id);
#else
    (void)chip_id;
    (void)mesh_id;
    (void)fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr LowLatencyPacketHeader*>(hdr), static_cast<uint16_t>(1));
#endif
}

struct Desc {
    uint32_t x, y, landing, sem, bytes, pad[3];
};

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_port_stage = get_compile_time_arg_val(0);
    constexpr uint32_t cb_port_desc = get_compile_time_arg_val(1);
    constexpr uint32_t payload = get_compile_time_arg_val(2);
    constexpr uint32_t slot_tiles = get_compile_time_arg_val(3);

    size_t a = 0;
    const uint32_t active = get_arg_val<uint32_t>(a++);
    if (!active) {
        return;
    }
    const uint32_t ready_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ready_x = get_arg_val<uint32_t>(a++);
    const uint32_t ready_y = get_arg_val<uint32_t>(a++);
    const uint16_t dst_chip = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_mesh = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);

    volatile tt_l1_ptr PACKET_HEADER_TYPE* ready_hdr = PacketHeaderPool::allocate_header();
    volatile tt_l1_ptr PACKET_HEADER_TYPE* data_hdr = PacketHeaderPool::allocate_header();
    route_to(ready_hdr, dst_chip, dst_mesh);
    route_to(data_hdr, dst_chip, dst_mesh);
    conn.open();

    ready_hdr->to_noc_unicast_atomic_inc(
        NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
    conn.wait_for_empty_write_slot();
    conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(ready_hdr), sizeof(PACKET_HEADER_TYPE));

    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    noc_semaphore_wait_min(ready, 1);
    noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
    noc_async_atomic_barrier();

    while (true) {
        cb_wait_front(cb_port_desc, 1);
        volatile tt_l1_ptr Desc* d = reinterpret_cast<volatile tt_l1_ptr Desc*>(get_read_ptr(cb_port_desc));
        const uint32_t bytes = d->bytes;
        if (bytes == 0) {
            cb_pop_front(cb_port_desc, 1);
            break;
        }
        const uint32_t x = d->x, y = d->y, landing = d->landing;
        const uint64_t sem = get_noc_addr(x, y, d->sem);
        cb_wait_front(cb_port_stage, slot_tiles);
        const uint32_t src = get_read_ptr(cb_port_stage);
        for (uint32_t o = 0; o < bytes; o += payload) {
            const uint32_t n = (bytes - o) < payload ? bytes - o : payload;
            noc_async_writes_flushed();  // the header's previous packet has left L1
            if (o + n == bytes) {
                data_hdr->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{get_noc_addr(x, y, landing + o), sem, 1, true}, n);
            } else {
                data_hdr->to_noc_unicast_write(NocUnicastCommandHeader{get_noc_addr(x, y, landing + o)}, n);
            }
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(src + o, n, reinterpret_cast<uint32_t>(data_hdr));
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_port_stage, slot_tiles);
        cb_pop_front(cb_port_desc, 1);
    }
    noc_async_writes_flushed();
    conn.close();
}
