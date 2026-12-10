// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Port sender (BRISC / NoC1), one per (direction, link), on its own fabric connection to the neighbour in that
// direction. Ready fence: once every active A cell of this chip has zeroed its arrival counters (FREED_SEM round 0),
// one header-only inc of the caller's ready_semaphore on the neighbour's opposite port (this chip runs the call: its
// landing zones and counters are this call's), then wait for the neighbour's ready before the first data packet. The
// ready_semaphore is the op's only state across calls: a neighbour's ready can land before this chip's program has
// started, so its word must stay reserved between calls; every fence takes back the one it waited for, so it is zero
// again after every call. Each entry the port reader stages goes to the same A cell on the neighbour, the last packet
// fused with an inc of that cell's arrival counter for (part, direction). With row blocks the fence repeats at every
// block end (a kBlockEnd descriptor): once every A cell of this chip has freed its landing zones (FREED_SEM), the
// ready inc to the neighbour, then the wait for the neighbour's, before the next block's first packet.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include <api/debug/kernel_profiler.hpp>
#include "indexer_fused_args.hpp"
#include "indexer_fused_roles.hpp"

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
    namespace ct = indexer_fused::port_sender_ct;
    namespace rt = indexer_fused::port_sender_rt;
    constexpr uint32_t cb_port_stage = get_compile_time_arg_val(ct::CB_PORT_STAGE);
    constexpr uint32_t cb_port_desc = get_compile_time_arg_val(ct::CB_PORT_DESC);
    constexpr uint32_t payload = get_compile_time_arg_val(ct::PAYLOAD);
    constexpr uint32_t slot_tiles = get_compile_time_arg_val(ct::SLOT_TILES);
    constexpr uint32_t xtile_bytes = get_compile_time_arg_val(ct::XTILE_BYTES);
    constexpr uint32_t depth = get_compile_time_arg_val(ct::DEPTH);
    constexpr uint32_t row_blocks = get_compile_time_arg_val(ct::ROW_BLOCKS);
    constexpr uint32_t freed_sem = get_compile_time_arg_val(ct::FREED_SEM);
    constexpr uint32_t active_cells = get_compile_time_arg_val(ct::ACTIVE_CELLS);

    const uint32_t active = get_arg_val<uint32_t>(rt::ACTIVE);
    if (!active) {
        return;
    }
    const uint32_t ready_addr = get_arg_val<uint32_t>(rt::READY_ADDR);
    const uint32_t ready_x = get_arg_val<uint32_t>(rt::READY_X);
    const uint32_t ready_y = get_arg_val<uint32_t>(rt::READY_Y);
    const uint16_t dst_chip = static_cast<uint16_t>(get_arg_val<uint32_t>(rt::DST_CHIP));
    const uint16_t dst_mesh = static_cast<uint16_t>(get_arg_val<uint32_t>(rt::DST_MESH));
    size_t a = rt::FABRIC;
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);

    volatile tt_l1_ptr PACKET_HEADER_TYPE* ready_hdr = PacketHeaderPool::allocate_header();
    volatile tt_l1_ptr PACKET_HEADER_TYPE* data_hdr = PacketHeaderPool::allocate_header();
    route_to(ready_hdr, dst_chip, dst_mesh);
    route_to(data_hdr, dst_chip, dst_mesh);
    conn.open();

    // Ready fence of block b: every active cell has signalled FREED_SEM b + 1 times (once for its zeroed counters, once
    // per block it freed), then this chip's ready to the neighbour, then the neighbour's.
    auto fence = [&](uint32_t b) {
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(freed_sem)), active_cells * (b + 1));
        ready_hdr->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(
            reinterpret_cast<uint32_t>(ready_hdr), sizeof(PACKET_HEADER_TYPE));
        DeviceZoneScopedN("p_fence");
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
        noc_async_atomic_barrier();
    };
    fence(0);
    DeviceZoneScopedN("p_send");
    // Every staged entry (up to the end of the slot ring) is sent before one flush and one pop.
    const uint32_t stage_slot_bytes = slot_tiles * xtile_bytes;
    uint32_t popped = 0;
    [[maybe_unused]] uint32_t block = 0;
    bool done = false;
    while (!done) {
        const uint32_t room = depth - popped % depth;
        cb_wait_front(cb_port_desc, 1);
        uint32_t n = 1;
        while (n < room && cb_pages_available_at_front(cb_port_desc, n + 1)) {
            ++n;
        }
        cb_wait_front(cb_port_stage, n * slot_tiles);
        DeviceZoneScopedN("p_pkt");
        uint32_t used = 0;
        for (; used < n && !done; ++used) {
            volatile tt_l1_ptr Desc* d =
                reinterpret_cast<volatile tt_l1_ptr Desc*>(get_read_ptr(cb_port_desc) + used * sizeof(Desc));
            const uint32_t bytes = d->bytes;
            if (bytes == 0) {
                done = true;
                continue;
            }
            if constexpr (row_blocks > 1) {
                if (bytes == indexer_fused::kBlockEnd) {
                    fence(++block);
                    continue;
                }
            }
            const uint32_t x = d->x, y = d->y, landing = d->landing;
            const uint64_t sem = get_noc_addr(x, y, d->sem);
            const uint32_t src = get_read_ptr(cb_port_stage) + used * stage_slot_bytes;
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
