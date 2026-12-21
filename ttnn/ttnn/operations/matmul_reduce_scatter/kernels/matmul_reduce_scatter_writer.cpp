// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter writer (BRISC, NoC1). Two roles, one source:
//
// matmul core (default):
//   A feed: A (this core's MC rows x Kt) is read by the grid row's first core and multicast along the row once, in
//     KB-wide windows, before step 0 (kernel_lib Mcast channel "a", on NoC1 beside the W feed on NoC0). It stays
//     resident in cb_a: cb_a holds exactly all of A, so for steps 1..G-1 the windows are only re-pushed (the data
//     sits where the pointers wrap to). Window 0 goes out in two k-halves (compute splits step 0's first K-block).
//   Per step t >= 1, in this order:
//     re-push A for step t (each reservation frees as compute finishes a K-block of step t-1);
//     when compute has packed step t-1 into cb_send (t-1 < G-1), tell the East and the West port of my link
//       (my field of a step-counter word, a program semaphore on the port core); the port then pulls my runs from
//       my L1 as soon as it sees my field, not when the whole link has signalled;
//     wait until the neighbours' partials for step t have landed in my cb_landing slot, then push the slot to compute.
//       One global arrival counter per direction (East runs come from chip s-1's East port, West runs from chip
//       s+1's West port), each incremented once per step by the notifier of that (direction, link) on this chip, in
//       step order: a cumulative count per direction is exact even when one neighbour runs a step ahead of the other
//       (one shared counter is not).
//   Last: write my block of the chip's own output (step G-1) to DRAM column by column as compute pushes it (Perf 2
//   relay_add_fused: the DRAM write overlaps the last relay add), and re-arm the arrival counter by subtracting what
//   this call consumed.
//
// port core (MRS_PORT): the fabric sender of one (direction, link). Opens its connection, runs the ready fence (tells
// the port of the neighbour that writes into this chip that this chip has started the call, and waits for the
// neighbour it writes into to say the same), then per step sends the runs of its 55 cores (packed back to back in
// cb_stage by the gather in the order the cores became ready; the gather's order table names each run's core) as full
// packets into the landing slots of the next column-workers on the neighbour chip,
// and one flushed increment to that chip's notifier (kernels/matmul_reduce_scatter_notifier.cpp). Sources and headers
// are flushed once per group of NUM_HEADERS packets.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/mrs_schedule.hpp"

#ifndef MRS_PORT
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t A_SENDS = get_compile_time_arg_val(0);  // first core of its grid row
    constexpr uint32_t B = get_compile_time_arg_val(1);
    constexpr uint32_t H = get_compile_time_arg_val(2);
    constexpr uint32_t WN = get_compile_time_arg_val(3);
    constexpr uint32_t MC = get_compile_time_arg_val(4);
    constexpr uint32_t G = get_compile_time_arg_val(5);
    constexpr uint32_t Kt = get_compile_time_arg_val(6);
    constexpr uint32_t KB = get_compile_time_arg_val(7);
    constexpr uint32_t STEP_SEM = get_compile_time_arg_val(8);
    constexpr uint32_t cb_a = get_compile_time_arg_val(9);
    constexpr uint32_t cb_send = get_compile_time_arg_val(10);
    constexpr uint32_t cb_landing = get_compile_time_arg_val(11);
    constexpr uint32_t cb_out = get_compile_time_arg_val(12);
    constexpr auto a_args = TensorAccessorArgs<13>();
    constexpr auto out_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto mc_a =
        McastArgs<get_named_compile_time_arg_val("a_ct_offset"), get_named_compile_time_arg_val("a_rt_offset")>();
    constexpr uint32_t NKB = Kt / KB;
    constexpr uint32_t A_WIN = MC * KB;

    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t arrival_addr[2] = {get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3)};  // East, West runs
    const uint32_t wk = get_arg_val<uint32_t>(4);
    const uint32_t y = get_arg_val<uint32_t>(5);
    const uint32_t port_x[2] = {get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(8)};  // East, West port of my link
    const uint32_t port_y[2] = {get_arg_val<uint32_t>(7), get_arg_val<uint32_t>(9)};
    const uint32_t sig_sem = get_arg_val<uint32_t>(10);  // my word of the ports' step counters (same on both ports)
    const uint32_t sig_inc = get_arg_val<uint32_t>(11);  // 1 in my field of that word

    const uint32_t a_tile = get_tile_size(cb_a);
    const uint32_t tile = get_tile_size(cb_out);
    const auto a = TensorAccessor(a_args, a_addr, a_tile);
    const auto out = TensorAccessor(out_args, out_addr, tile);
    const uint32_t step_sem = get_semaphore(STEP_SEM + sig_sem);

    Noc noc;
    CircularBuffer a_buf(cb_a);
    {
        auto a_tx = mc_a.optional_sender(noc);
        auto a_rx = mc_a.optional_receiver(noc);
        const uint32_t m0 = y * MC;
        for (uint32_t kb = 0; kb < NKB; ++kb) {
            a_buf.reserve_back(A_WIN);  // free at step 0: cb_a holds all of A
            // Window 0 goes out as two k-halves [0, KB / 2) and [KB / 2, KB), in place (MC runs of a half each, one
            // multicast per run), each pushed as MC x (its k-width) tiles: compute runs step 0's first K-block per half,
            // so the first matmul waits for half of the first window.
            const uint32_t parts = (kb == 0 && KB >= 2) ? 2 : 1;
            const uint32_t dst = a_buf.get_write_ptr();
            for (uint32_t h = 0; h < parts; ++h) {
                const uint32_t k_lo = h == 0 ? 0 : KB / 2;
                const uint32_t k_hi = parts == 1 ? KB : (h == 0 ? KB / 2 : KB);
                if constexpr (A_SENDS) {
                    {
                        MaybeDeviceZoneScope("WR-A-READ");
                        for (uint32_t i = 0; i < MC; ++i) {
                            for (uint32_t k = k_lo; k < k_hi; ++k) {
                                if constexpr (MRS_DO_AREAD) {
                                    noc_async_read(
                                        a.get_noc_addr((m0 + i) * Kt + kb * KB + k), dst + (i * KB + k) * a_tile, a_tile);
                                }
                            }
                        }
                        noc_async_read_barrier();
                    }
                    if constexpr (mc_a.active) {
                        MaybeDeviceZoneScope("WR-A-MC");
                        if (parts == 1) {
                            a_tx->send(dst, dst, MRS_DO_AMC ? A_WIN * a_tile : MRS_STUB_MCAST_BYTES);
                        } else {
                            for (uint32_t i = 0; i < MC; ++i) {
                                const uint32_t run = dst + (i * KB + k_lo) * a_tile;
                                a_tx->send(run, run, MRS_DO_AMC ? (k_hi - k_lo) * a_tile : MRS_STUB_MCAST_BYTES);
                            }
                        }
                    }
                } else {
                    MaybeDeviceZoneScope("WR-A-RX");
                    for (uint32_t r = 0; r < (parts == 1 ? 1 : MC); ++r) {
                        a_rx->receive();
                    }
                }
                a_buf.push_back(MC * (k_hi - k_lo));
            }
        }
    }

    uint32_t incs[2] = {0, 0};
    for (uint32_t t = 1; t < G; ++t) {
        {
            MaybeDeviceZoneScope("WR-A");
            for (uint32_t kb = 0; kb < NKB; ++kb) {
                a_buf.reserve_back(A_WIN);
                a_buf.push_back(A_WIN);
            }
        }
        {
            MaybeDeviceZoneScope("WR-SIGNAL");
            const mrs::StepCols prev = mrs::step_cols(wk, t - 1, B, H, WN);
            const uint32_t ntiles = mrs::tiles_of(prev, MC);
            cb_wait_front(cb_send, ntiles);
            for (uint32_t d = 0; d < 2; ++d) {
                if (mrs::run_of(prev, d, MC).count > 0) {
                    noc_semaphore_inc(get_noc_addr(port_x[d], port_y[d], step_sem), sig_inc);
                }
            }
            cb_pop_front(cb_send, ntiles);  // the slot is never reused within the call: the port reads it later
        }
        {
            MaybeDeviceZoneScope("WR-LAND");
            const mrs::StepCols sc = mrs::step_cols(wk, t, B, H, WN);
            const uint32_t ntiles = mrs::tiles_of(sc, MC);
            // The notifier of each incoming (direction, link) increments every core of the link's rows once per
            // step, whether or not the core has a run that way.
            for (uint32_t d = 0; d < 2; ++d) {
                ++incs[d];
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr[d]), incs[d]);
            }
            cb_reserve_back(cb_landing, ntiles);
            cb_push_back(cb_landing, ntiles);
        }
    }
    {
        const mrs::StepCols sc = mrs::step_cols(wk, G - 1, B, H, WN);
        const uint32_t ntiles = mrs::tiles_of(sc, MC);
        {
            // The first output column (compute's relay pass pushes per block): the wait for the step's last landing
            // and the last add's first block. WR-OUT-WRITE below also holds the waits for the later columns.
            MaybeDeviceZoneScope("WR-OUT-WAIT");
            cb_wait_front(cb_out, sc.n ? MC : ntiles);
        }
        MaybeDeviceZoneScope("WR-OUT-WRITE");
        const uint32_t src = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < sc.n; ++j) {
            const uint32_t f = sc.r + j * WN;
            cb_wait_front(cb_out, (j + 1) * MC);  // column by column: the DRAM write overlaps the add
            for (uint32_t i = 0; i < MC; ++i) {
                if constexpr (MRS_DO_OUT) {
                    noc_async_write(src + (j * MC + i) * tile, out.get_noc_addr((y * MC + i) * B + f), tile);
                }
            }
        }
        if constexpr (mrs::SPLIT) {
            cb_wait_front(cb_out, ntiles);
            for (uint32_t i = 0; i < sc.hn; ++i) {  // the half column: rows h0 .. h0 + hn - 1 of frame col hf
                if constexpr (MRS_DO_OUT) {
                    noc_async_write(
                        src + (sc.n * MC + i) * tile, out.get_noc_addr((y * MC + sc.h0 + i) * B + sc.hf), tile);
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, ntiles);
    }
    for (uint32_t d = 0; d < 2; ++d) {
        if (incs[d] > 0) {
            noc_semaphore_inc(get_noc_addr(arrival_addr[d]), 0u - incs[d]);
        }
    }
    noc_async_atomic_barrier();
}

#else  // MRS_PORT

#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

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

// Port sender (BRISC on NoC0): the step's runs, packed back to back in cb_stage by the gather,
// go out as full packets (PKT tiles, the production payload) that span runs: a packet whose tiles belong to several
// runs is one scatter write (<= 4 chunks, one per destination core). No packet carries an increment; after the step's
// last packet one header-only atomic increment with flush = true goes to the notifier of my (direction, link) on the
// peer chip. The receiving router delivers this connection's packets in order and issues a flushed increment only
// after every earlier write it delivered is acknowledged (router_local_delivery.hpp local_atomic_inc ->
// flush_write_to_noc_pipeline), so the notifier's count k means steps 0..k-1 have landed; it fans that out to the
// link's matmul cores (kernels/matmul_reduce_scatter_notifier.cpp).
void kernel_main() {
    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t WN = get_compile_time_arg_val(2);
    constexpr uint32_t MC = get_compile_time_arg_val(3);
    constexpr uint32_t G = get_compile_time_arg_val(4);
    constexpr uint32_t CAP = get_compile_time_arg_val(5);  // cb_stage tiles
    constexpr uint32_t cb_landing = get_compile_time_arg_val(6);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(7);
    constexpr uint32_t ROWS = get_compile_time_arg_val(8);
    constexpr uint32_t PKT = get_compile_time_arg_val(9);  // tiles per full packet
    constexpr uint32_t cb_order = get_compile_time_arg_val(10);
    constexpr uint32_t OCAP = get_compile_time_arg_val(11);  // order-table words
    constexpr uint32_t NUM_HEADERS = 4;                    // packets per flush (header ring)

    size_t a = 0;
    const uint32_t d = get_arg_val<uint32_t>(a++);
    const uint32_t y0 = get_arg_val<uint32_t>(a++);
    const uint32_t y1 = get_arg_val<uint32_t>(a++);
    const uint32_t ready_addr = get_arg_val<uint32_t>(a++);
    const uint32_t notify_addr = get_arg_val<uint32_t>(a++);  // the notifier's counter (global semaphore)
    const uint32_t ntf_x = get_arg_val<uint32_t>(a++);        // the notifier of my (direction, link) on the peer
    const uint32_t ntf_y = get_arg_val<uint32_t>(a++);
    const uint32_t peer_x = get_arg_val<uint32_t>(a++);
    const uint32_t peer_y = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    uint32_t vx[WN], vy[ROWS];
    for (uint32_t i = 0; i < WN; ++i) {
        vx[i] = get_arg_val<uint32_t>(a++);
    }
    for (uint32_t i = 0; i < ROWS; ++i) {
        vy[i] = get_arg_val<uint32_t>(a++);
    }
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);  // appended last

    const uint32_t tile = get_tile_size(cb_stage);
    const uint32_t landing_base = get_write_ptr(cb_landing);  // same address on every core and chip
    const uint32_t base = get_read_ptr(cb_stage);
    constexpr uint32_t SHIFT = B % WN;
    volatile tt_l1_ptr uint32_t* order = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_order));
    const uint32_t ncores = (y1 - y0) * WN;
    uint32_t ks = 0;  // runs taken from the order table so far

    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[NUM_HEADERS];
    for (uint32_t h = 0; h < NUM_HEADERS; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    volatile tt_l1_ptr PACKET_HEADER_TYPE* ntf_hdr = PacketHeaderPool::allocate_header();  // constant: sent as is
    route_one_hop(ntf_hdr, dst_chip_id, dst_mesh_id);
    ntf_hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{get_noc_addr(ntf_x, ntf_y, notify_addr), 1, true});
    conn.open();
    {
        {
            MaybeDeviceZoneScope("PS-FENCE-SEND");
            hdrs[0]->to_noc_unicast_atomic_inc(
                NocUnicastAtomicIncCommandHeader{get_noc_addr(peer_x, peer_y, ready_addr), 1, true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address(
                reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        }
        MaybeDeviceZoneScope("PS-FENCE-WAIT");
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
        noc_async_atomic_barrier();
    }

    uint32_t rpos = 0;  // tiles popped so far (cb_stage front); mod CAP is the L1 position
    uint32_t sent = 0;  // tiles sent since the last pop
    uint32_t u = 0;     // packets since the last flush
    uint64_t caddr[NOC_SCATTER_WRITE_MAX_CHUNKS];
    uint16_t csize[NOC_SCATTER_WRITE_MAX_CHUNKS];
    uint32_t chunks = 0, ptiles = 0;
    const auto pop_ring = [&](uint32_t n) {  // mrs::RING_SPLIT: dev builds split a pop at the ring's end
        const uint32_t room = CAP - rpos % CAP;
        if (mrs::RING_SPLIT && n > room) {
            cb_pop_front(cb_stage, room);
            cb_pop_front(cb_stage, n - room);
        } else {
            cb_pop_front(cb_stage, n);
        }
    };
    const auto emit = [&]() {
        if (ptiles == 0) {
            return;
        }
        const uint32_t ps = (rpos + sent) % CAP;
        {
            MrsZoneSum1("PS-STAGE-WAIT");  // waiting for the gather
            cb_wait_front(cb_stage, sent + ptiles);
        }
        volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[u];
        if (chunks == 1) {
            hdr->to_noc_unicast_write(NocUnicastCommandHeader{caddr[0]}, ptiles * tile);
        } else {
            hdr->to_noc_unicast_scatter_write(
                NocUnicastScatterCommandHeader(caddr, csize, static_cast<uint8_t>(chunks)), ptiles * tile);
        }
        {
            MrsZoneSum2("PS-LINK-WAIT");  // waiting for a free router slot (link back-pressure)
            conn.wait_for_empty_write_slot();
        }
        if constexpr (MRS_DO_SEND) {  // the transport ablation drops the data packets and keeps every notify
            conn.send_current_slot_non_blocking(base + ps * tile, ptiles * tile, reinterpret_cast<uint32_t>(hdr));
        }
        sent += ptiles;
        chunks = 0;
        ptiles = 0;
        if (++u == NUM_HEADERS) {
            noc_async_writes_flushed();  // sources and headers have left L1
            pop_ring(sent);
            rpos += sent;
            sent = 0;
            u = 0;
        }
    };
    for (uint32_t t = 0; t + 1 < G; ++t) {
        MaybeDeviceZoneScope("PS-SEND");
        uint32_t count = 0;  // runs my way this step: the gather pushes exactly these, in readiness order
        for (uint32_t i = 0; i < ncores; ++i) {
            count += mrs::run_of(mrs::step_cols(i % WN, t, B, H, WN), d, MC).count > 0 ? 1 : 0;
        }
        for (uint32_t k = 0; k < count; ++k) {
            {
                // The run's core is in the order table once its first tile is pushed (the gather writes the entry
                // before the push).
                MrsZoneSum1("PS-STAGE-WAIT");
                cb_wait_front(cb_stage, sent + ptiles + 1);
            }
            invalidate_l1_cache();
            const uint32_t i = order[ks % OCAP];
            ++ks;
            const uint32_t w = i % WN;
            const uint32_t yy = y0 + i / WN;
            const mrs::Run run = mrs::run_of(mrs::step_cols(w, t, B, H, WN), d, MC);
            // Landing slot t + 1 of worker w + SHIFT starts where my send slot t of worker w does.
            const uint32_t off = mrs::tiles_before(w, t, B, H, WN, MC) + run.first;
            const uint32_t dw = (w + SHIFT) % WN;
            uint32_t done = 0;
            while (done < run.count) {
                if (chunks == NOC_SCATTER_WRITE_MAX_CHUNKS) {
                    emit();
                }
                const uint32_t room_cb = CAP - (rpos + sent) % CAP;  // a packet never wraps cb_stage
                const uint32_t lim = room_cb < PKT ? room_cb : PKT;
                const uint32_t left = run.count - done;
                const uint32_t take = left < lim - ptiles ? left : lim - ptiles;
                caddr[chunks] = get_noc_addr(vx[dw], vy[yy], landing_base + (off + done) * tile);
                csize[chunks] = static_cast<uint16_t>(take * tile);
                ++chunks;
                ptiles += take;
                done += take;
                if (ptiles == lim) {
                    emit();
                }
            }
        }
        emit();  // the step's last packet, partial if the runs do not fill it
        {
            MrsZoneSum2("PS-LINK-WAIT");
            conn.wait_for_empty_write_slot();
        }
        conn.send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(ntf_hdr), sizeof(PACKET_HEADER_TYPE));
    }
    noc_async_writes_flushed();
    if (sent > 0) {
        pop_ring(sent);
    }
    conn.close();
}

#endif
