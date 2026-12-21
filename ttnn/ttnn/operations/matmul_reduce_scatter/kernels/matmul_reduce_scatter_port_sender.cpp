// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port core sender (BRISC, NoC1): one fabric connection (this port's direction and link).
//
// Fence: tell the neighbour's port that sends into this chip that this call has started (a header-only increment of
// its `ready`), and send nothing before the neighbour has said the same: no landing slot of the neighbour is
// overwritten while its previous call still reads it.
// Then, per col-pair group (the R_l link rows of col-pair i), one 8 KB packet per item into the landing slot of the
// core that consumes it on the next chip: col-pair i + Q (next ring step, same q) is computed there by grid column
// g2 = (i + Q) % C as its k2 = (i + Q) / C-th item, its j = k2 - k0(g2)-th arrival (k0 = that column's step-0 items).
// The group's last packet is a fused write + increment of the group leader's arrival counter for this direction;
// packets of one channel land in order, so the increment covers the whole group.
//
// HELPER BYPASS (why raw WorkerToFabricEdmSender, not dataflow_kernel_lib's FabricStreamSender): the kernel_lib CCL
// helper programs 1-D hop-distance routes only (ttnn/cpp/ttnn/kernel_lib/ccl/ccl_helpers_dataflow.hpp:301-304,
// "routing is intra-mesh and hop-distance based"); this op runs under FABRIC_2D_TORUS_XY, where a packet is routed by
// its destination chip (fabric_set_unicast_route(hdr, chip_id, mesh_id), route_one_hop below). The calls are copied
// from examples/fabric_all_gather and fabric_reduce_scatter.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

// Stage zones: compiled in only for a per-stage breakdown (host define MRS_STAGE_ZONES, env TT_MRS_STAGE_ZONES=1).
// Always on, the per-round zones overflow the device profiler's buffer under eval/ccl_perf.py's 600-call protocol.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_STAGE_ZONES)
#include <api/debug/kernel_profiler.hpp>
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

using namespace tt::tt_fabric;

// One hop: 2D fabrics route by destination fabric node, 1D fabrics by hop count (ROUTING_MODE from the build).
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
    constexpr uint32_t cb_port_items = get_compile_time_arg_val(0);
    constexpr uint32_t item_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t C = get_compile_time_arg_val(3);
    constexpr uint32_t Q = get_compile_time_arg_val(4);
    constexpr uint32_t G = get_compile_time_arg_val(5);
    constexpr uint32_t R_l = get_compile_time_arg_val(6);
    constexpr uint32_t item_bytes = item_tiles * tile_bytes;
    constexpr uint32_t group_tiles = R_l * item_tiles;
    constexpr uint32_t num_headers = R_l + 1;  // one per item of a group in flight, plus the ready signal
    static_assert(num_headers <= 12, "the header pool holds 12 headers per RISC");

    size_t ai = 0;
    const uint32_t d = get_arg_val<uint32_t>(ai++);
    const uint32_t landing_addr = get_arg_val<uint32_t>(ai++);  // cb_arrival base on every matmul core, every chip
    const uint32_t arrival_sem = get_arg_val<uint32_t>(ai++);   // the downstream leaders' counter for direction d
    const uint32_t ready_addr = get_arg_val<uint32_t>(ai++);    // global: mine, and the peer port's
    const uint32_t ready_x = get_arg_val<uint32_t>(ai++);       // the peer chip's port that sends into this chip
    const uint32_t ready_y = get_arg_val<uint32_t>(ai++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(ai++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(ai++));
    uint32_t xs[C], ys[R_l];
    for (uint32_t k = 0; k < C; ++k) {
        xs[k] = get_arg_val<uint32_t>(ai++);
    }
    for (uint32_t k = 0; k < R_l; ++k) {
        ys[k] = get_arg_val<uint32_t>(ai++);
    }
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(ai);  // appended last

    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
    for (uint32_t h = 0; h < num_headers; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
#ifdef MRS_ABL_FABRIC
    // ablation: no exchange at all (the matmul cores do not wait for arrivals); drain the gathered groups
    for (uint32_t i = d; i < (G - 1) * Q; i += 2) {
        cb_wait_front(cb_port_items, group_tiles);
        cb_pop_front(cb_port_items, group_tiles);
    }
    (void)conn;
    (void)hdrs;
#else
    conn.open();

    {
        volatile tt_l1_ptr PACKET_HEADER_TYPE* hr = hdrs[R_l];
        {
            MaybeDeviceZoneScope("fence_send");
            hr->to_noc_unicast_atomic_inc(
                NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hr), sizeof(PACKET_HEADER_TYPE));
        }
        MaybeDeviceZoneScope("fence_wait");
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
        noc_async_atomic_barrier();
    }

    for (uint32_t i = d; i < (G - 1) * Q; i += 2) {
        const uint32_t i2 = i + Q;
        const uint32_t g2 = i2 % C;
        const uint32_t k0 = (Q - g2 + C - 1) / C;  // step-0 items of column g2 (g2 < C <= Q)
        const uint32_t j = i2 / C - k0;
        const uint32_t dst_l1 = landing_addr + j * item_bytes;
        {
            MaybeDeviceZoneScope("send_wait");
            cb_wait_front(cb_port_items, group_tiles);
        }
        MaybeDeviceZoneScope("send");
        const uint32_t rp = get_read_ptr(cb_port_items);
        for (uint32_t rr = 0; rr < R_l; ++rr) {
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[rr];
            const uint64_t dst = get_noc_addr(xs[g2], ys[rr], dst_l1);
            if (rr + 1 == R_l) {
                const uint64_t ctr = get_noc_addr(xs[g2], ys[rr], arrival_sem);
#ifdef MRS_ABL_ETHPAY
                // ablation: keep the arrival signal, send no payload
                hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{ctr, 1, true});
                conn.wait_for_empty_write_slot();
                conn.send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
                continue;
#else
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{dst, ctr, 1, true}, item_bytes);
#endif
            } else {
#ifdef MRS_ABL_ETHPAY
                continue;
#endif
                hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, item_bytes);
            }
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(rp + rr * item_bytes, item_bytes, reinterpret_cast<uint32_t>(hdr));
        }
        noc_async_writes_flushed();  // sources + headers have left L1 before the slot and headers are reused
        cb_pop_front(cb_port_items, group_tiles);
    }
    conn.close();
#endif
}
