// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port sender, TILE-STREAM variant (perf experiment transport_link_rate, TT_TLR_SPAN=1).
//
// Same fence, walk, landing addresses, batching and grouped arrival signal as matmul_reduce_scatter_port_sender.cpp,
// but the packets are cut from the unit's tile stream instead of one packet per core: a packet holds up to
// `pkt_tiles` (= the router's max payload in tiles, 7 at 14 KiB) tiles in at most two chunks, each chunk a run of one
// core's tiles written to that core's landing slot (scatter write when two). A packet is closed (sent) when it is
// full, when it has two chunks, at the ring end (its payload must be contiguous in L1), right after the last tile of a
// group leader (that packet carries the leader's flushed increment, fused), before an empty leader's header-only
// increment, and at the end of each unit (packets never wait for the next item).
// The stage CB is a ring of R single-tile pages (the reader pulls each core's tiles to the next ring tiles).
//
// Raw-API note: WorkerToFabricEdmSender + packet headers, as the base sender.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/transport_link_rate/mrs/kernels/matmul_reduce_scatter_common.hpp"

using namespace tt::tt_fabric;

namespace sender_rt {
enum : uint32_t {
    N_CORES,
    N_UNITS,
    LAND_BASE,
    ARR_SEM,
    READY_ADDR,
    SEND_READY,
    READY_X,
    READY_Y,
    DST_CHIP_ID,
    DST_MESH_ID,
    COUNT
};
}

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
    constexpr uint32_t C = get_compile_time_arg_val(0);
    constexpr uint32_t P_land = get_compile_time_arg_val(1);
    constexpr uint32_t D_land = get_compile_time_arg_val(2);
    constexpr uint32_t pkt_tiles = get_compile_time_arg_val(3);  // tiles per full packet
    constexpr uint32_t R = get_compile_time_arg_val(4);          // ring tiles
    constexpr uint32_t lines_m = get_compile_time_arg_val(5);
    constexpr uint32_t lines_n = get_compile_time_arg_val(6);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t batch = get_compile_time_arg_val(8);
    constexpr uint32_t flush_group = get_compile_time_arg_val(9);
    constexpr uint32_t cb_stage = mrs::cb::PORT_STAGE;
    static_assert(batch >= 1 && batch + 1 <= 8, "packet header pool");
    static_assert(flush_group >= 1, "flush group");
    constexpr uint32_t pieces_idx = 0;

    const uint32_t n_cores = get_arg_val<uint32_t>(sender_rt::N_CORES);
    const uint32_t n_units = get_arg_val<uint32_t>(sender_rt::N_UNITS);
    const uint32_t land_base = get_arg_val<uint32_t>(sender_rt::LAND_BASE);
    const uint32_t arr_sem = get_arg_val<uint32_t>(sender_rt::ARR_SEM);
    const uint32_t ready_addr = get_arg_val<uint32_t>(sender_rt::READY_ADDR);
    const bool send_ready = get_arg_val<uint32_t>(sender_rt::SEND_READY) != 0;
    const uint32_t ready_x = get_arg_val<uint32_t>(sender_rt::READY_X);
    const uint32_t ready_y = get_arg_val<uint32_t>(sender_rt::READY_Y);
    const uint16_t dst_chip = static_cast<uint16_t>(get_arg_val<uint32_t>(sender_rt::DST_CHIP_ID));
    const uint16_t dst_mesh = static_cast<uint16_t>(get_arg_val<uint32_t>(sender_rt::DST_MESH_ID));
    const uint32_t cores_idx = sender_rt::COUNT;
    const uint32_t units_idx = cores_idx + n_cores;
    size_t fabric_idx = units_idx + 2 * n_units;

    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fabric_idx);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[batch];
    for (uint32_t h = 0; h < batch; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip, dst_mesh);
    }
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr_inc = PacketHeaderPool::allocate_header();
    route_one_hop(hdr_inc, dst_chip, dst_mesh);
    conn.open();

    {
        MaybeDeviceZoneScope("ps_fence");
        if (send_ready) {
            hdrs[0]->to_noc_unicast_atomic_inc(
                NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address(
                reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        }
        if (n_units > 0) {
            volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
            noc_semaphore_wait_min(ready, 1);
            noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
            noc_async_atomic_barrier();
        }
    }

    const uint32_t stage_base = get_read_ptr(cb_stage);
    uint32_t pos = 0;          // ring tiles sent (start of the pending packet)
    uint32_t held_t = 0;       // tiles sent but not popped
    uint32_t held_p = 0;       // packets sent since the last flush (headers in use)
    uint32_t pt = 0, nck = 0;  // pending packet: tiles, chunks
    uint32_t c0 = 0;           // tiles of chunk 0
    uint64_t a0 = 0, a1 = 0;   // chunk destinations
    uint64_t inc = 0;          // pending packet's fused increment (0: none)
    auto release = [&]() {
        if (held_p > 0) {
            noc_async_writes_flushed();
            cb_pop_front(cb_stage, held_t);
            held_t = 0;
            held_p = 0;
        }
    };
    auto emit = [&]() {
        if (pt == 0) {
            return;
        }
        if (held_p == batch) {
            release();
        }
        volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[held_p];
        const uint32_t bytes = pt * tile_bytes;
        if (nck == 1) {
            if (inc != 0) {
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{a0, inc, 1, true}, bytes);
            } else {
                hdr->to_noc_unicast_write(NocUnicastCommandHeader{a0}, bytes);
            }
        } else {
            const uint16_t s0 = static_cast<uint16_t>(c0 * tile_bytes);
            if (inc != 0) {
                hdr->to_noc_fused_unicast_scatter_write_atomic_inc(
                    NocUnicastScatterAtomicIncFusedCommandHeader({a0, a1}, inc, {s0}, 1, true), bytes);
            } else {
                hdr->to_noc_unicast_scatter_write(NocUnicastScatterCommandHeader({a0, a1}, {s0}), bytes);
            }
        }
        conn.wait_for_empty_write_slot();
        conn.send_current_slot_non_blocking(
            stage_base + (pos % R) * tile_bytes, bytes, reinterpret_cast<uint32_t>(hdr));
        pos += pt;
        held_t += pt;
        ++held_p;
        pt = nck = c0 = 0;
        inc = 0;
    };

    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t w1 = get_arg_val<uint32_t>(units_idx + 2 * u + 1);
        const uint32_t ch = w1 & 0xFF, rot_m = (w1 >> 8) & 0xF, rot_n = (w1 >> 12) & 0xF;
        const uint32_t ord_down = w1 >> 16;
        const uint32_t slot = land_base + (ord_down % D_land) * P_land * tile_bytes;
        MaybeDeviceZoneScope("ps_unit");
        for (uint32_t j = 0; j < n_cores; ++j) {
            const uint32_t cw = get_arg_val<uint32_t>(cores_idx + j);
            const uint32_t x = cw & 0xFF, y = (cw >> 8) & 0xFF;
            const uint32_t m_idx = (cw >> 16) & 0x1F, n_idx = (cw >> 21) & 0x1F, half = (cw >> 26) & 0x1;
            const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
            const uint32_t tiles = mrs::line_extent(dims & 0xFFFF, lines_m, m_idx, rot_m) *
                                   mrs::line_extent(dims >> 16, lines_n, n_idx, rot_n);
            const uint64_t ctr = get_noc_addr(x, y, arr_sem);
            const bool leader = (j % flush_group) == flush_group - 1 || j + 1 == n_cores;
            if (tiles == 0) {
                if (leader) {
                    emit();  // the group's writes go before its increment
                    hdr_inc->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{ctr, 1, true});
                    conn.wait_for_empty_write_slot();
                    conn.send_payload_flush_blocking_from_address(
                        reinterpret_cast<uint32_t>(hdr_inc), sizeof(PACKET_HEADER_TYPE));
                }
                continue;
            }
            uint32_t t = 0;
            while (t < tiles) {
                if (nck == 2 || (pt > 0 && (pos + pt) % R == 0)) {
                    emit();  // two chunks used, or the next tile wraps the ring
                }
                const uint32_t ring_left = R - (pos + pt) % R;
                uint32_t k = tiles - t;
                if (k > pkt_tiles - pt) {
                    k = pkt_tiles - pt;
                }
                if (k > ring_left) {
                    k = ring_left;
                }
                cb_wait_front(cb_stage, held_t + pt + k);
                const uint64_t dst = get_noc_addr(x, y, slot + t * tile_bytes);
                if (nck == 0) {
                    a0 = dst;
                    c0 = k;
                } else {
                    a1 = dst;
                }
                ++nck;
                pt += k;
                t += k;
                if (t == tiles && leader) {
                    inc = ctr;
                    emit();
                } else if (pt == pkt_tiles) {
                    emit();
                }
            }
        }
        emit();  // never hold a partial packet across items
    }
    {
        MaybeDeviceZoneScope("ps_close");
        release();
        noc_async_writes_flushed();
        conn.close();
    }
}
