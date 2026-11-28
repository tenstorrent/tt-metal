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
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

#ifdef AC_TRACE
#define AC_TS(name, v) DeviceTimestampedData(name, v)
#else
#define AC_TS(name, v)
#endif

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
    constexpr uint32_t xtile_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t depth = get_compile_time_arg_val(5);

    size_t a = 0;
    const uint32_t active = get_arg_val<uint32_t>(a++);
    if (!active) {
        return;
    }
#ifdef IF_ABL_A
    return;
#endif
    const uint32_t ready_addr = get_arg_val<uint32_t>(a++);
    // Direct multi-hop sends: one routed header per destination chip (index = hops - 1), reached through this port's
    // connection; a ready to each of them (at the port that receives that chip's writes to us) and one from each.
    constexpr uint32_t MAX_HOPS = 3;
    const uint32_t n_hops = get_arg_val<uint32_t>(a++);
    ASSERT(n_hops >= 1 && n_hops <= MAX_HOPS);
    uint16_t dst_chip[MAX_HOPS], dst_mesh[MAX_HOPS];
    uint32_t ready_x[MAX_HOPS], ready_y[MAX_HOPS];
    for (uint32_t h = 0; h < n_hops; ++h) {
        dst_chip[h] = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
        dst_mesh[h] = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
        ready_x[h] = get_arg_val<uint32_t>(a++);
        ready_y[h] = get_arg_val<uint32_t>(a++);
    }
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);

    volatile tt_l1_ptr PACKET_HEADER_TYPE* ready_hdr[MAX_HOPS];
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[MAX_HOPS];
    for (uint32_t h = 0; h < n_hops; ++h) {
        ready_hdr[h] = PacketHeaderPool::allocate_header();
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_to(ready_hdr[h], dst_chip[h], dst_mesh[h]);
        route_to(hdrs[h], dst_chip[h], dst_mesh[h]);
    }
    conn.open();

    for (uint32_t h = 0; h < n_hops; ++h) {
        ready_hdr[h]->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x[h], ready_y[h], ready_addr), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(
            reinterpret_cast<uint32_t>(ready_hdr[h]), sizeof(PACKET_HEADER_TYPE));
    }

    {
        MaybeDeviceZoneScope("p_fence");
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        noc_semaphore_wait_min(ready, n_hops);
        noc_semaphore_inc(get_noc_addr(ready_addr), 0u - n_hops);
        noc_async_atomic_barrier();
    }
    MaybeDeviceZoneScope("p_send");
    // Every staged entry (up to the end of the slot ring) is sent before one flush and one pop.
    const uint32_t stage_slot_bytes = slot_tiles * xtile_bytes;
    uint32_t popped = 0;
    bool done = false;
    while (!done) {
        const uint32_t room = depth - popped % depth;
        cb_wait_front(cb_port_desc, 1);
        uint32_t n = 1;
        while (n < room && cb_pages_available_at_front(cb_port_desc, n + 1)) {
            ++n;
        }
        cb_wait_front(cb_port_stage, n * slot_tiles);
        MaybeDeviceZoneScope("p_pkt");
        uint32_t used = 0;
        for (; used < n && !done; ++used) {
            volatile tt_l1_ptr Desc* d =
                reinterpret_cast<volatile tt_l1_ptr Desc*>(get_read_ptr(cb_port_desc) + used * sizeof(Desc));
            const uint32_t bytes = d->bytes;
            if (bytes == 0) {
                done = true;
                continue;
            }
            const uint32_t x = d->x, y = d->y, landing = d->landing;
            volatile tt_l1_ptr PACKET_HEADER_TYPE* data_hdr = hdrs[d->pad[0] - 1];
            const uint64_t sem = get_noc_addr(x, y, d->sem);
            const uint32_t src = get_read_ptr(cb_port_stage) + used * stage_slot_bytes;
            AC_TS("x_send", (uint64_t(x) << 40) | (uint64_t(y) << 32) | bytes);
            for (uint32_t o = 0; o < bytes; o += payload) {
                const uint32_t chunk = (bytes - o) < payload ? bytes - o : payload;
                noc_async_writes_flushed();  // the header's previous packet has left L1
                if (o + chunk == bytes) {
                    data_hdr->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{get_noc_addr(x, y, landing + o), sem, 1, true}, chunk);
                } else {
                    data_hdr->to_noc_unicast_write(NocUnicastCommandHeader{get_noc_addr(x, y, landing + o)}, chunk);
                }
                conn.wait_for_empty_write_slot();
                conn.send_current_slot_non_blocking(src + o, chunk, reinterpret_cast<uint32_t>(data_hdr));
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_port_stage, used * slot_tiles);
        cb_pop_front(cb_port_desc, used);
        popped += used;
    }
    noc_async_writes_flushed();
    conn.close();
}
