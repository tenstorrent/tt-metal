// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port sender (BRISC, dedicated NoC1 or NoC0 for swapped ports), fabric half of send_piece.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/matmul_reduce_scatter_common.hpp"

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
    namespace ct = mrs::port_sender_ct;
    constexpr uint32_t C = get_compile_time_arg_val(ct::C);
    constexpr uint32_t P_land = get_compile_time_arg_val(ct::P_LAND);
    constexpr uint32_t D_land = get_compile_time_arg_val(ct::D_LAND);
    constexpr uint32_t pkt_tiles = get_compile_time_arg_val(ct::PKT_TILES);
    constexpr uint32_t D_stage = get_compile_time_arg_val(ct::D_STAGE);
    constexpr uint32_t lines_m = get_compile_time_arg_val(ct::LINES_M);
    constexpr uint32_t lines_n = get_compile_time_arg_val(ct::LINES_N);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    constexpr uint32_t batch = get_compile_time_arg_val(ct::BATCH);
    constexpr uint32_t flush_group = get_compile_time_arg_val(ct::FLUSH_GROUP);
    constexpr bool PACK = get_compile_time_arg_val(ct::PACK) != 0;
    constexpr uint32_t pkt_bytes = pkt_tiles * tile_bytes;
    constexpr uint32_t cb_stage = mrs::cb::PORT_STAGE;
    constexpr uint32_t pieces_idx = mrs::port_sender_common::COUNT;
    static_assert(batch >= 1 && batch + 1 <= 8, "packet header pool: <= 8 headers here");
    static_assert(flush_group >= 1, "flush group");

    const uint32_t n_cores = get_arg_val<uint32_t>(mrs::port_sender_rt::N_CORES);
    const uint32_t n_units = get_arg_val<uint32_t>(mrs::port_sender_rt::N_UNITS);
    const uint32_t cores_idx = mrs::port_sender_rt::COUNT;
    const uint32_t tail_idx = cores_idx + n_cores;
    const uint32_t flags = get_arg_val<uint32_t>(tail_idx + mrs::port_sender_rt::tail::FLAGS);
    const bool send_ready = ((flags >> 16) & 0x1u) != 0;
    if (n_units == 0 && !send_ready) {
        return;
    }

    const uint32_t land_cb = flags & 0xFFu;
    const uint32_t dir = (flags >> 8) & 0xFFu;
    const uint32_t land_base = get_write_ptr(land_cb);
    const uint32_t arr_sem = get_common_arg_val<uint32_t>(
        dir == 0 ? mrs::port_sender_common::ARR_FWD_SEM : mrs::port_sender_common::ARR_BWD_SEM);
    const uint32_t ready_addr = get_common_arg_val<uint32_t>(mrs::port_sender_common::READY_ADDR);
    const uint32_t ready_xy = get_arg_val<uint32_t>(tail_idx + mrs::port_sender_rt::tail::READY_XY);
    const uint32_t dst_node = get_arg_val<uint32_t>(tail_idx + mrs::port_sender_rt::tail::DST_NODE);
    const uint32_t ready_x = ready_xy & 0xFFFFu;
    const uint32_t ready_y = ready_xy >> 16;
    const uint16_t dst_chip = static_cast<uint16_t>(dst_node & 0xFFFFu);
    const uint16_t dst_mesh = static_cast<uint16_t>(dst_node >> 16);
    const uint32_t units_idx = tail_idx + mrs::port_sender_rt::tail::COUNT;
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

    // ---- fence ----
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

    // ---- send ----
    const uint32_t stage_base = get_read_ptr(cb_stage);
    uint32_t pos = 0, held = 0;
    auto release = [&]() {
        if (held > 0) {
            noc_async_writes_flushed();
            cb_pop_front(cb_stage, held);
            held = 0;
        }
    };
    auto send_inc = [&](uint64_t ctr) {
        hdr_inc->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{ctr, 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdr_inc), sizeof(PACKET_HEADER_TYPE));
    };
    if constexpr (PACK) {
        for (uint32_t u = 0; u < n_units; ++u) {
            const uint32_t w1 = get_arg_val<uint32_t>(units_idx + 2 * u + 1);
            const uint32_t ch = w1 & 0xFFu;
            const uint32_t rot_m = (w1 >> 8) & 0xFu;
            const uint32_t rot_n = (w1 >> 12) & 0xFu;
            const uint32_t ord_down = w1 >> 16;
            const uint32_t slot = land_base + (ord_down % D_land) * P_land * tile_bytes;
            MaybeDeviceZoneScope("ps_unit");
            uint64_t addrs[mrs::pack::MAX_CHUNKS];
            uint16_t sizes[mrs::pack::MAX_CHUNKS];
            uint64_t pend[mrs::pack::MAX_CHUNKS];
            uint32_t fill = 0, nch = 0, npend = 0;
            auto close_pkt = [&]() {
                if (nch == 0) {
                    return;
                }
                if (held == batch) {
                    release();
                }
                {
                    MaybeDeviceZoneScope("ps_stage_wait");
                    cb_wait_front(cb_stage, held + 1);
                }
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[held];
                if (nch == 1) {
                    hdr->to_noc_unicast_write(NocUnicastCommandHeader{addrs[0]}, fill * tile_bytes);
                } else {
                    hdr->to_noc_unicast_scatter_write(
                        NocUnicastScatterCommandHeader(addrs, sizes, static_cast<uint8_t>(nch)), fill * tile_bytes);
                }
                {
                    MaybeDeviceZoneScope("ps_slot_wait");
                    conn.wait_for_empty_write_slot();
                }
                conn.send_current_slot_non_blocking(
                    stage_base + (pos % D_stage) * pkt_bytes, fill * tile_bytes, reinterpret_cast<uint32_t>(hdr));
                ++pos;
                ++held;
                for (uint32_t i = 0; i < npend; ++i) {
                    send_inc(pend[i]);
                }
                fill = nch = npend = 0;
            };
            for (uint32_t j = 0; j < n_cores; ++j) {
                const uint32_t cw = get_arg_val<uint32_t>(cores_idx + j);
                const uint32_t x = cw & 0xFFu;
                const uint32_t y = (cw >> 8) & 0xFFu;
                const uint32_t m_idx = (cw >> 16) & 0x1Fu;
                const uint32_t n_idx = (cw >> 21) & 0x1Fu;
                const uint32_t half = (cw >> 26) & 0x1u;
                const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
                const uint32_t tiles = mrs::line_extent(dims & 0xFFFFu, lines_m, m_idx, rot_m) *
                                       mrs::line_extent(dims >> 16, lines_n, n_idx, rot_n);
                const uint64_t ctr = get_noc_addr(x, y, arr_sem);
                const bool leader = (j % flush_group) == flush_group - 1 || j + 1 == n_cores;
                if (tiles == 0) {
                    if (leader) {
                        close_pkt();
                        send_inc(ctr);
                    }
                    continue;
                }
                for (uint32_t t0 = 0; t0 < tiles;) {
                    if (nch == mrs::pack::MAX_CHUNKS) {
                        close_pkt();
                    }
                    const uint32_t take = tiles - t0 < pkt_tiles - fill ? tiles - t0 : pkt_tiles - fill;
                    addrs[nch] = get_noc_addr(x, y, slot + t0 * tile_bytes);
                    sizes[nch] = static_cast<uint16_t>(take * tile_bytes);
                    ++nch;
                    fill += take;
                    t0 += take;
                    if (t0 == tiles && leader) {
                        pend[npend++] = ctr;
                    }
                    if (fill == pkt_tiles) {
                        close_pkt();
                    }
                }
            }
            close_pkt();
        }
    }
    for (uint32_t u = 0; u < (PACK ? 0 : n_units); ++u) {
        const uint32_t w1 = get_arg_val<uint32_t>(units_idx + 2 * u + 1);
        const uint32_t ch = w1 & 0xFFu;
        const uint32_t rot_m = (w1 >> 8) & 0xFu;
        const uint32_t rot_n = (w1 >> 12) & 0xFu;
        const uint32_t ord_down = w1 >> 16;
        const uint32_t slot = land_base + (ord_down % D_land) * P_land * tile_bytes;
        MaybeDeviceZoneScope("ps_unit");
        for (uint32_t j = 0; j < n_cores; ++j) {
            const uint32_t cw = get_arg_val<uint32_t>(cores_idx + j);
            const uint32_t x = cw & 0xFFu;
            const uint32_t y = (cw >> 8) & 0xFFu;
            const uint32_t m_idx = (cw >> 16) & 0x1Fu;
            const uint32_t n_idx = (cw >> 21) & 0x1Fu;
            const uint32_t half = (cw >> 26) & 0x1u;
            const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
            const uint32_t tiles = mrs::line_extent(dims & 0xFFFFu, lines_m, m_idx, rot_m) *
                                   mrs::line_extent(dims >> 16, lines_n, n_idx, rot_n);
            const uint32_t npk = (tiles + pkt_tiles - 1) / pkt_tiles;
            const uint64_t ctr = get_noc_addr(x, y, arr_sem);
            const bool leader = (j % flush_group) == flush_group - 1 || j + 1 == n_cores;
            if (npk == 0) {
                if (leader) {
                    send_inc(ctr);
                }
                continue;
            }
            for (uint32_t p = 0; p < npk; ++p) {
                if (held == batch) {
                    release();
                }
                cb_wait_front(cb_stage, held + 1);
                const uint32_t t0 = p * pkt_tiles;
                const uint32_t bytes = (tiles - t0 < pkt_tiles ? tiles - t0 : pkt_tiles) * tile_bytes;
                const uint64_t dst = get_noc_addr(x, y, slot + t0 * tile_bytes);
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[held];
                if (leader && p + 1 == npk) {
                    hdr->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{dst, ctr, 1, true}, bytes);
                } else {
                    hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
                }
                conn.wait_for_empty_write_slot();
                conn.send_current_slot_non_blocking(
                    stage_base + (pos % D_stage) * pkt_bytes, bytes, reinterpret_cast<uint32_t>(hdr));
                ++pos;
                ++held;
            }
        }
    }
    {
        MaybeDeviceZoneScope("ps_close");
        release();
        noc_async_writes_flushed();
        conn.close();
    }
}
