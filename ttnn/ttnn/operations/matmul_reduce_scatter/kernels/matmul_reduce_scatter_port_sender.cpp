// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port sender (BRISC, NoC1) of port (direction d, link l): the only producer on its
// fabric connection (one router channel per link and direction).
//
// 1. Ready fence: one header-only atomic inc to the ready counter of the next chip's opposite port (it writes into
//    this chip), then wait for this port's own ready (the next chip has started this call, so its landing slots and
//    arrival counters are free) and consume it.
// 2. For every unit popped from cb_port_stage, for each row: one packet with the row's rt x ct bf16 tiles, written
//    into the landing slot of the core that adds them on the next chip, fused with an increment of that core's
//    arrival counter for direction d (the core waits for it before seeding DEST).
// The sender code is the measured port sender of examples/fabric_reduce_scatter (_PORT_SENDER): raw
// WorkerToFabricEdmSender with a ring of pre-routed headers and one flush per batch. The kernel-lib CCL helper
// (ttnn/cpp/ttnn/kernel_lib/ccl/ccl_helpers_dataflow.hpp:302) routes by 1-D hop count over FabricConnectionManager
// args; this op's connections come from ttnn.setup_fabric_connection under the 2D torus config and route by
// destination chip id.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
// Stage zones are permanent; the host compiles them in (MRS_STAGE_ZONES) only for a per-stage breakdown run
// (TT_MRS_STAGE_ZONES=1): the whole-op perf protocol traces 600 programs per profiler read, which leaves ~2 zones per
// RISC per program in the device profiler's DRAM buffer.
#ifndef MaybeDeviceZoneScope
#ifdef MRS_STAGE_ZONES
#include <api/debug/kernel_profiler.hpp>
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

using namespace tt::tt_fabric;

inline void route_one_hop(volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint16_t chip_id, uint16_t mesh_id) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0)) || defined(EMULE_FABRIC_2D)
    (void)fabric_set_unicast_route(hdr, chip_id, mesh_id);
#else
    (void)chip_id;
    (void)mesh_id;
    (void)fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr LowLatencyPacketHeader*>(hdr), static_cast<uint16_t>(1));
#endif
}

void kernel_main() {
    constexpr uint32_t cb_port_stage = get_compile_time_arg_val(0);
    constexpr uint32_t slot_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t num_headers = get_compile_time_arg_val(3);
    constexpr uint32_t slot_bytes = slot_tiles * tile_bytes;

    size_t arg = 0;
    const uint32_t landing_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t arrival_addr = get_arg_val<uint32_t>(arg++);  // the next chip's counter for this direction
    const uint32_t ready_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t ready_peer_x = get_arg_val<uint32_t>(arg++);
    const uint32_t ready_peer_y = get_arg_val<uint32_t>(arg++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(arg++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(arg++));
    const uint32_t gc = get_arg_val<uint32_t>(arg++);
    const uint32_t n_rows = get_arg_val<uint32_t>(arg++);
    const uint32_t rows_idx = arg;  // per row: NoC y | rt << 16
    arg += n_rows;
    const uint32_t xs_idx = arg;  // per grid column: NoC x
    arg += gc;
    const uint32_t n_units = get_arg_val<uint32_t>(arg++);
    const uint32_t units_idx = arg;  // per unit: dst column | dst landing slot << 8 | ct << 16
    arg += n_units;

    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
    for (uint32_t h = 0; h < num_headers; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    conn.open();
    {
        MaybeDeviceZoneScope("port_ready_fence");
        hdrs[0]->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_peer_x, ready_peer_y, ready_addr), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
        noc_async_atomic_barrier();
    }

    uint32_t h = 0;
    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t word = get_arg_val<uint32_t>(units_idx + u);
        const uint32_t x = get_arg_val<uint32_t>(xs_idx + (word & 0xFF));
        const uint32_t landing = landing_addr + ((word >> 8) & 0xFF) * slot_bytes;
        const uint32_t ct = word >> 16;
        {
            MaybeDeviceZoneScope("port_cb_wait");
            cb_wait_front(cb_port_stage, n_rows * slot_tiles);
        }
        uint32_t src = get_read_ptr(cb_port_stage);
        {
            MaybeDeviceZoneScope("port_send");
            for (uint32_t k = 0; k < n_rows; ++k) {
                const uint32_t row = get_arg_val<uint32_t>(rows_idx + k);
                const uint32_t y = row & 0xFFFF;
                const uint32_t bytes = (row >> 16) * ct * tile_bytes;
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
                h = (h + 1 == num_headers) ? 0 : h + 1;
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{
                        get_noc_addr(x, y, landing), get_noc_addr(x, y, arrival_addr), 1, true},
                    bytes);
                conn.wait_for_empty_write_slot();
                conn.send_current_slot_non_blocking(src, bytes, reinterpret_cast<uint32_t>(hdr));
                src += slot_bytes;
            }
            noc_async_writes_flushed();  // payloads and headers have left L1 before the slots and headers are reused
        }
        cb_pop_front(cb_port_stage, n_rows * slot_tiles);
    }
    conn.close();
}
