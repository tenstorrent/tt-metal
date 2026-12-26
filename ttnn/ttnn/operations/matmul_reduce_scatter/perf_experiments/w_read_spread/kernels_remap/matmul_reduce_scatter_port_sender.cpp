// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port sender (BRISC, NoC1): the fabric half of hand_off (TRANSPORT), plus the call fence and
// the landing credits.
//
// fence:   if the neighbour's opposite port writes into this chip, send it one `ready` increment of its credit
//          semaphore (a chip running this call has finished its previous one, so its landing slots are free).
// send:    per round, per unit, per served core, per packet: one fabric write of the staged packet into the same
//          matmul core's landing slot on the neighbour (slot = (round * A + unit) % (D_ROUND * A), A = the
//          neighbour's arrivals per round in this direction; the landing CBs are scratch-backed, so the address is the
//          same on every chip). A group leader's last packet is a fused write + flushed atomic increment of its
//          arrival counter (the router drains the channel's earlier writes first: the whole group has landed).
//          Round r waits until this port's credit semaphore reached 1 (ready) + max(0, r - D_ROUND + 1).
// credits: the local matmul cores report each consumed landing round (credit_in); once every core of the link has,
//          one fabric increment goes to the neighbour's opposite port. Forwarding is polled inside every wait of this
//          kernel, so two ports waiting on each other's credits cannot deadlock.
// At the end the credit semaphore (persistent global) is re-armed by subtracting what this call consumed.
//
// Raw-API note: WorkerToFabricEdmSender + packet headers, as examples/fabric_reduce_scatter's port sender.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/w_read_spread/kernels_remap/matmul_reduce_scatter_common.hpp"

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
    constexpr uint32_t piece_bytes = get_compile_time_arg_val(0);
    constexpr uint32_t pkt_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t npk = get_compile_time_arg_val(2);
    constexpr uint32_t D_STAGE = get_compile_time_arg_val(4);
    constexpr uint32_t stage_pages = D_STAGE * npk;
    constexpr uint32_t cb_stage = mrs::cb::STAGE;
    constexpr uint32_t NH = 4;  // packet headers in flight (one per unflushed packet)

    size_t a = 0;
    const uint32_t n_cores = get_arg_val<uint32_t>(a++);
    const uint32_t n_units = get_arg_val<uint32_t>(a++);
    const uint32_t R = get_arg_val<uint32_t>(a++);
    const uint32_t d_round = get_arg_val<uint32_t>(a++);
    const uint32_t recv_a = get_arg_val<uint32_t>(a++);    // the neighbour's arrivals per round in this direction
    const uint32_t land_cap = get_arg_val<uint32_t>(a++);  // its landing CB capacity in pieces
    const uint32_t land_cb = get_arg_val<uint32_t>(a++);   // LAND_FWD / LAND_BWD
    const uint32_t arr_sem = get_arg_val<uint32_t>(a++);
    const uint32_t credit_addr = get_arg_val<uint32_t>(a++);
    const bool send_ready = get_arg_val<uint32_t>(a++) != 0;
    const uint32_t peer_xy = get_arg_val<uint32_t>(a++);
    const uint32_t n_credit_fwd = get_arg_val<uint32_t>(a++);
    const uint32_t n_credit_in = get_arg_val<uint32_t>(a++);
    const uint32_t credit_in_addr = get_semaphore(get_arg_val<uint32_t>(a++));
    const uint32_t n_report = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint32_t cores_idx = a;
    a += n_cores;

    // the landing CB spans the port cores too: same address here as on every matmul core of every chip
    const uint32_t land_base = get_write_ptr(land_cb);
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[NH];
    for (uint32_t h = 0; h < NH; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip, dst_mesh);
    }
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr_inc = PacketHeaderPool::allocate_header();
    route_one_hop(hdr_inc, dst_chip, dst_mesh);
    conn.open();

    const uint64_t peer_credit = get_noc_addr(peer_xy & 0xFFFF, peer_xy >> 16, credit_addr);
    auto send_inc = [&]() {  // header-only increment of the peer port's credit semaphore
        hdr_inc->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{peer_credit, 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdr_inc), sizeof(PACKET_HEADER_TYPE));
    };
    volatile tt_l1_ptr uint32_t* credit_in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(credit_in_addr);
    uint32_t fwd_done = 0;
    auto forward = [&]() {
        while (fwd_done < n_credit_fwd) {
            invalidate_l1_cache();
            if (*credit_in < (fwd_done + 1) * n_report) {
                break;
            }
            send_inc();
            ++fwd_done;
        }
    };

    {
        MaybeDeviceZoneScope("ps_fence");
        if (send_ready) {
            send_inc();
        }
    }
    volatile tt_l1_ptr uint32_t* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(credit_addr);
    const uint32_t stage_base = get_read_ptr(cb_stage);  // page 0 at launch
    uint32_t held = 0, h = 0, pos = 0;  // pages sent but not popped / header ring / pages sent this call
    auto release = [&]() {
        if (held > 0) {
            noc_async_writes_flushed();
            for (uint32_t i = 0; i < held; ++i) {
                cb_pop_front(cb_stage, 1);  // one page at a time: a pop must not straddle the CB end
            }
            held = 0;
        }
    };
    for (uint32_t r = 0; r < R; ++r) {
        if (n_units > 0) {
            MaybeDeviceZoneScope("ps_credit_wait");
            const uint32_t need = 1 + (r >= d_round ? r - d_round + 1 : 0);
            while (true) {
                invalidate_l1_cache();
                if (*credit >= need) {
                    break;
                }
                forward();
            }
        }
        for (uint32_t u = 0; u < n_units; ++u) {
            MaybeDeviceZoneScope("ps_unit");
            const uint32_t slot = land_base + ((r * recv_a + u) % land_cap) * piece_bytes;
            for (uint32_t j = 0; j < n_cores; ++j) {
                const uint32_t cw = get_arg_val<uint32_t>(cores_idx + j);
                const uint32_t x = cw & 0xFFFF, y = (cw >> 16) & 0x7FFF;
                const bool leader = (cw >> 31) != 0;
                for (uint32_t k = 0; k < npk; ++k) {
                    if (held == NH) {
                        release();
                    }
                    if (!cb_pages_available_at_front(cb_stage, held + 1)) {
                        release();  // never hold staged pages while waiting: the reader may need them
                        MaybeDeviceZoneScope("ps_stage_wait");
                        while (!cb_pages_available_at_front(cb_stage, 1)) {
                            forward();
                        }
                    }
                    const uint32_t off = k * pkt_bytes;
                    const uint32_t bytes = piece_bytes - off < pkt_bytes ? piece_bytes - off : pkt_bytes;
                    const uint64_t dst = get_noc_addr(x, y, slot + off);
                    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
                    h = (h + 1 == NH) ? 0 : h + 1;
                    if (leader && k + 1 == npk) {
                        hdr->to_noc_fused_unicast_write_atomic_inc(
                            NocUnicastAtomicIncFusedCommandHeader{dst, get_noc_addr(x, y, arr_sem), 1, true}, bytes);
                    } else {
                        hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
                    }
                    conn.wait_for_empty_write_slot();
                    conn.send_current_slot_non_blocking(
                        stage_base + (pos % stage_pages) * pkt_bytes, bytes, reinterpret_cast<uint32_t>(hdr));
                    ++held;
                    ++pos;
                }
            }
        }
    }
    release();
    while (fwd_done < n_credit_fwd) {
        forward();
    }
    noc_async_writes_flushed();
    conn.close();
    if (n_credit_in > 0) {
        while (true) {
            invalidate_l1_cache();
            if (*credit >= n_credit_in) {
                break;
            }
        }
        noc_semaphore_inc(get_noc_addr(credit_addr), 0u - n_credit_in);
        noc_async_atomic_barrier();
    }
}
