// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port core sender (BRISC, NoC1): one fabric connection (this port's direction and link).
//
// Fence: tell the neighbour's port that sends into this chip that this call has started (a header-only increment of
// its `ready`), and send nothing before the neighbour has said the same: no landing slot of the neighbour is
// overwritten while its previous call still reads it.
// Then, per col-pair group n (col-pair i = d + 2n, the R_l link rows of it): the matmul cores of grid column g = i % C
// push their items into slot n % port_depth of cb_port_items (item rr at rr * item bytes) and each increments my
// counter for column g; once all R_l have, the group goes out as full packets of P = max_payload / tile tiles (3 at
// 14400 B instead of one 8 KB packet per item: the router pays per packet). A packet is a scatter write of the 1..3
// item pieces it holds, each into the landing slot of the core that consumes it on the next chip: col-pair i + Q
// (next ring step, same q) is computed there by grid column g2 = (i + Q) % C as its k2 = (i + Q) / C-th item, its
// j = k2 - k0(g2)-th arrival (k0 = that column's step-0 items). The group's last packet is a fused scatter write +
// flushed increment of the group leader's arrival counter for this direction: the receiving router waits for every
// earlier write of the channel before it increments, so the increment covers the whole group. After the packets have
// left L1 the slot is released: `sent` = groups sent (the matmul cores' slot credit). The slots' address is published
// in my `base` semaphore at the start (reset to 0 at launch).
//
// HELPER BYPASS (why raw WorkerToFabricEdmSender, not dataflow_kernel_lib's FabricStreamSender): the kernel_lib CCL
// helper programs 1-D hop-distance routes only (ttnn/cpp/ttnn/kernel_lib/ccl/ccl_helpers_dataflow.hpp:301-304,
// "routing is intra-mesh and hop-distance based"); this op runs under FABRIC_2D_TORUS_XY, where a packet is routed by
// its destination chip (fabric_set_unicast_route(hdr, chip_id, mesh_id), route_one_hop below). The calls are copied
// from examples/fabric_all_gather and fabric_reduce_scatter. Perf 1 (perf_experiments/port_transport) also uses raw
// scatter-write headers (to_noc_unicast_scatter_write, to_noc_fused_unicast_scatter_write_atomic_inc), which no
// kernel_lib helper offers: packing a 5-item group into 3 full packets instead of 5 took the exchange alone from
// 117.4 to 104.9 us (the router pays per packet).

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
    constexpr uint32_t port_depth = get_compile_time_arg_val(7);
    constexpr uint32_t sem_port_col0 = get_compile_time_arg_val(8);
    constexpr uint32_t sem_port_sent = get_compile_time_arg_val(9);
    constexpr uint32_t sem_port_base = get_compile_time_arg_val(10);
    constexpr uint32_t max_payload = get_compile_time_arg_val(11);
    constexpr uint32_t item_bytes = item_tiles * tile_bytes;
    constexpr uint32_t group_tiles = R_l * item_tiles;
    constexpr uint32_t group_bytes = group_tiles * tile_bytes;
    constexpr uint32_t P = max_payload / tile_bytes;  // tiles per packet
    constexpr uint32_t n_pkts = (group_tiles + P - 1) / P;
    static_assert(P >= 1 && P / item_tiles + 2 <= NOC_SCATTER_WRITE_MAX_CHUNKS, "a packet spans <= 4 item pieces");
    static_assert(
        (group_tiles - 1) / item_tiles - ((n_pkts - 1) * P) / item_tiles + 1 <=
            NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS,
        "the last packet (fused scatter write + increment) spans <= 2 items");
    constexpr uint32_t num_headers = n_pkts + 1;  // one per packet of a group in flight, plus the ready signal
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
#ifdef MRS_ABL_XCHG
    return;  // ablation: the exchange is stubbed
#endif
    const uint32_t slots = get_write_ptr(cb_port_items);  // port_depth group slots, written by the matmul cores
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_port_base)) = slots;
    volatile tt_l1_ptr uint32_t* sent = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_port_sent));
    uint32_t taken[C];  // groups of each grid column so far
    for (uint32_t k = 0; k < C; ++k) {
        taken[k] = 0;
    }

    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
    for (uint32_t h = 0; h < num_headers; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    conn.open();

    {
        MaybeDeviceZoneScope("fence");
        volatile tt_l1_ptr PACKET_HEADER_TYPE* hr = hdrs[num_headers - 1];
        hr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hr), sizeof(PACKET_HEADER_TYPE));
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
        noc_async_atomic_barrier();
    }

    uint32_t n = 0;  // group index
    for (uint32_t i = d; i < (G - 1) * Q; i += 2, ++n) {
        const uint32_t i2 = i + Q;
        const uint32_t g2 = i2 % C;
        const uint32_t k0 = (Q - g2 + C - 1) / C;  // step-0 items of column g2 (g2 < C <= Q)
        const uint32_t j = i2 / C - k0;
        const uint32_t dst_l1 = landing_addr + j * item_bytes;
        {
            MaybeDeviceZoneScope("send_wait");
            const uint32_t g = i % C;
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_port_col0 + g)), R_l * ++taken[g]);
        }
        MaybeDeviceZoneScope("send");
        const uint32_t rp = slots + (n % port_depth) * group_bytes;
        for (uint32_t pk = 0; pk < n_pkts; ++pk) {
            const uint32_t s0 = pk * P;
            const uint32_t e0 = s0 + P < group_tiles ? s0 + P : group_tiles;
            uint64_t addrs[NOC_SCATTER_WRITE_MAX_CHUNKS] = {0, 0, 0, 0};
            uint16_t sizes[NOC_SCATTER_WRITE_MAX_CHUNKS - 1] = {0, 0, 0};
            uint32_t nch = 0;
            for (uint32_t t = s0; t < e0;) {  // the item pieces of tiles [s0, e0)
                const uint32_t rr = t / item_tiles;
                const uint32_t ce = (rr + 1) * item_tiles < e0 ? (rr + 1) * item_tiles : e0;
                addrs[nch] = get_noc_addr(xs[g2], ys[rr], dst_l1 + (t - rr * item_tiles) * tile_bytes);
                if (nch < NOC_SCATTER_WRITE_MAX_CHUNKS - 1) {
                    sizes[nch] = static_cast<uint16_t>((ce - t) * tile_bytes);
                }
                ++nch;
                t = ce;
            }
            const uint32_t bytes = (e0 - s0) * tile_bytes;
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[pk];
            if (pk + 1 == n_pkts) {
                const uint64_t ctr = get_noc_addr(xs[g2], ys[R_l - 1], arrival_sem);
                if (nch == 1) {
                    hdr->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{addrs[0], ctr, 1, true}, bytes);
                } else {
                    hdr->to_noc_fused_unicast_scatter_write_atomic_inc(
                        NocUnicastScatterAtomicIncFusedCommandHeader({addrs[0], addrs[1]}, ctr, {sizes[0]}, 1, true),
                        bytes);
                }
            } else if (nch == 1) {
                hdr->to_noc_unicast_write(NocUnicastCommandHeader{addrs[0]}, bytes);
            } else {
                hdr->to_noc_unicast_scatter_write(
                    NocUnicastScatterCommandHeader(addrs, sizes, static_cast<uint8_t>(nch)), bytes);
            }
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(rp + s0 * tile_bytes, bytes, reinterpret_cast<uint32_t>(hdr));
        }
        noc_async_writes_flushed();  // sources + headers have left L1 before the slot and headers are reused
        *sent = n + 1;               // slot n % port_depth may be rewritten
    }
    conn.close();
}
