// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm — port sender (RISCV_0 / NoC1), one per (direction, link). Adapted from the fabric_all_gather
// example's port sender (one fabric connection, a ring of pre-routed headers, a flush per batch); the route is a
// chip-level multicast along the group's direction (as the in-tree multicast all-gather,
// ttnn/cpp/ttnn/operations/ccl/all_gather/device/kernels/multicast_writer.cpp): every chip in range receives each
// packet at the same NoC address (the same output page, the same counter).
//
//   ready : (link 0) multicast one increment of the hub's ready counter of every chip in my direction;
//   go    : wait until the hub says every chip in my direction has started this call;
//   data  : the chunks the port reader stages (own slice), into the same output pages of every chip in range; the
//           link's last chunk of row r is a fused write + increment of counter[slot(r)][p] on row r's stats core.
//   order : landing-order pacing. The routers favour forwarded traffic over a chip's own injection, so on the
//           busiest links the slices would land out of column order (east: the slice injected at the last hop lands
//           first; west: the far-end slice starves the next one), leaving whole slices of the last row for the
//           statistics chain after the last landing. A gated port sends its k-th row only once its upstream
//           same-direction port has finished min(k + lag, R) rows (R = rows with chunks on this link), so it lands
//           `lag` rows behind. Progress arrives as increments of a gate word in this port core's persistent
//           scratch: a forward port signals the next chip's forward port with a 1-hop header-only packet after each
//           row; a backward port's progress has to travel east, so it increments its sibling forward port's relay
//           word (local NoC) and that port forwards each increment to the next chip's backward port. The words are
//           re-armed by decrement at the end (zero at every call boundary; the ready fence orders calls).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "all_gather_rms_norm_chunk_walk.hpp"

using namespace tt::tt_fabric;

namespace {
// Chip-level multicast: hops[i] chips in fabric direction i (EAST, WEST, NORTH, SOUTH), from the first-hop neighbour.
inline void route_mcast(
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint16_t chip_id, uint16_t mesh_id, const uint16_t* hops) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0)) || defined(EMULE_FABRIC_2D)
    fabric_set_mcast_route(hdr, chip_id, mesh_id, hops[0], hops[1], hops[2], hops[3]);
#else
    (void)chip_id;
    (void)mesh_id;
    hdr->to_chip_multicast(MulticastRoutingCommandHeader{
        static_cast<uint8_t>(1), static_cast<uint8_t>(hops[0] + hops[1] + hops[2] + hops[3])});
#endif
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t run_pages = get_compile_time_arg_val(2);
    constexpr uint32_t num_banks = get_compile_time_arg_val(3);
    constexpr uint32_t group = get_compile_time_arg_val(4);
    constexpr uint32_t G = get_compile_time_arg_val(5);
    constexpr uint32_t sem_go = get_compile_time_arg_val(6);
    constexpr auto out_args = TensorAccessorArgs<7>();
    constexpr uint32_t chunk_bytes = run_pages * page_bytes;
    constexpr uint32_t num_headers = group + 3;  // data ring + the ready header + 2 pacing-signal headers

    size_t a = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t rows = get_arg_val<uint32_t>(a++);
    const uint32_t GWt = get_arg_val<uint32_t>(a++);
    const uint32_t Wt = get_arg_val<uint32_t>(a++);
    const uint32_t p = get_arg_val<uint32_t>(a++);
    const uint32_t link = get_arg_val<uint32_t>(a++);
    const uint32_t num_links = get_arg_val<uint32_t>(a++);
    const uint32_t total = get_arg_val<uint32_t>(a++);                               // chunks I send (host-counted)
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));  // first-hop neighbour
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    uint16_t hops[4];
    for (uint32_t i = 0; i < 4; ++i) {
        hops[i] = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    }
    const uint32_t send_ready = get_arg_val<uint32_t>(a++);  // link 0: announce my start to the chips in range
    const uint32_t ready_addr = get_arg_val<uint32_t>(a++);  // the peers' hub counter for my direction
    const uint32_t hub_x = get_arg_val<uint32_t>(a++);
    const uint32_t hub_y = get_arg_val<uint32_t>(a++);
    const uint32_t counters = get_arg_val<uint32_t>(a++);  // landing counters base (scratch, same on every core)
    const uint32_t rows_per_stats = get_arg_val<uint32_t>(a++);
    const uint32_t n_stats = get_arg_val<uint32_t>(a++);
    const uint32_t stats_idx = a;  // n_stats x (x << 16 | y): stats core of rows [s*rps, (s+1)*rps)
    a += n_stats;
    // landing-order pacing (scratch words on this port core: 0 gate, 1 relay)
    const uint32_t lag_rows = get_arg_val<uint32_t>(a++);   // rows the upstream port must be ahead
    const uint32_t link_rows = get_arg_val<uint32_t>(a++);  // R: rows with chunks on this link (same upstream)
    const uint32_t gate_en = get_arg_val<uint32_t>(a++);    // wait on my gate word before each row
    const uint32_t sig_en = get_arg_val<uint32_t>(a++);     // after each row: +1 on the next chip's fwd gate word
    const uint32_t sig_xy = get_arg_val<uint32_t>(a++);
    const uint32_t relay_en = get_arg_val<uint32_t>(a++);  // forward my relay word's increments: next chip's bwd gate
    const uint32_t relay_xy = get_arg_val<uint32_t>(a++);
    const uint32_t up_en = get_arg_val<uint32_t>(a++);  // after each row: +1 on my sibling fwd port's relay word
    const uint32_t up_xy = get_arg_val<uint32_t>(a++);

    const auto out = TensorAccessor(out_args, out_addr, page_bytes);
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);  // appended last
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
    for (uint32_t h = 0; h < num_headers; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_mcast(hdrs[h], dst_chip_id, dst_mesh_id, hops);
    }
    // 1-hop signal headers with constant targets: sent non-blocking (a resend while the previous copy is still being
    // read sends the same bytes)
    volatile tt_l1_ptr PACKET_HEADER_TYPE* sig_hdr = hdrs[group + 1];
    volatile tt_l1_ptr PACKET_HEADER_TYPE* relay_hdr = hdrs[group + 2];
    {
        uint16_t hops1[4];
        for (uint32_t i = 0; i < 4; ++i) {
            hops1[i] = hops[i] != 0 ? 1 : 0;  // the first-hop neighbour only
        }
        route_mcast(sig_hdr, dst_chip_id, dst_mesh_id, hops1);
        route_mcast(relay_hdr, dst_chip_id, dst_mesh_id, hops1);
        sig_hdr->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(sig_xy >> 16, sig_xy & 0xffff, counters), 1, true});
        relay_hdr->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(relay_xy >> 16, relay_xy & 0xffff, counters), 1, true});
    }
    volatile tt_l1_ptr uint32_t* gate_word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counters);
    volatile tt_l1_ptr uint32_t* relay_word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counters + 4);
    uint32_t relayed = 0;
    auto send_hdr = [&](volatile tt_l1_ptr PACKET_HEADER_TYPE* sh) {
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(sh), sizeof(PACKET_HEADER_TYPE));
    };
    auto pump_relay = [&]() {
        while (relayed < *relay_word) {
            send_hdr(relay_hdr);
            ++relayed;
        }
    };
    conn.open();
    {
        MaybeDeviceZoneScope("AGR-PS-FENCE");
        if (send_ready) {
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[group];
            hdr->to_noc_unicast_atomic_inc(
                NocUnicastAtomicIncCommandHeader{get_noc_addr(hub_x, hub_y, ready_addr), 1, true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
        }
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_go)), 1);
    }
    {
        MaybeDeviceZoneScope("AGR-PS-DATA");
        uint32_t chunks_left = total;
        uint32_t h = 0, unflushed = 0;
        uint32_t k_rows = 0, cur_row = 0xffffffffu;
        for_each_own_chunk(
            rows,
            GWt,
            Wt,
            p,
            num_banks,
            run_pages,
            link,
            num_links,
            [&](uint32_t r, uint32_t, uint32_t out_page, uint32_t n, bool last_of_row) {
                if (relay_en) {
                    pump_relay();
                }
                if (r != cur_row) {  // first chunk of my k-th row
                    cur_row = r;
                    if (gate_en) {
                        const uint32_t need_up = k_rows + lag_rows < link_rows ? k_rows + lag_rows : link_rows;
                        while (*gate_word < need_up) {
                            if (relay_en) {
                                pump_relay();
                            }
                        }
                    }
                    ++k_rows;
                }
                cb_wait_front(cb, run_pages * (unflushed + 1));
                const uint32_t src = get_read_ptr(cb) + unflushed * chunk_bytes;
                const uint32_t bytes = n * page_bytes;
                const uint64_t dst = out.get_noc_addr(out_page, 0, 0);
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
                h = (h + 1 == group) ? 0 : h + 1;
#ifdef AGR_ABL_XPORT
                // ablation: no payload; the row's arrival increment still goes (header only)
                (void)src;
                (void)dst;
                if (last_of_row) {
                    const uint32_t s = r / rows_per_stats;
                    const uint32_t slot = r - s * rows_per_stats;
                    const uint32_t e = get_arg_val<uint32_t>(stats_idx + s);
                    const uint64_t cnt = get_noc_addr(e >> 16, e & 0xffff, counters + (slot * G + p) * 4);
                    hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{cnt, 1, true});
                    conn.wait_for_empty_write_slot();
                    conn.send_payload_flush_non_blocking_from_address(
                        reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
                }
#else
                if (last_of_row) {
                    const uint32_t s = r / rows_per_stats;
                    const uint32_t slot = r - s * rows_per_stats;
                    const uint32_t e = get_arg_val<uint32_t>(stats_idx + s);
                    const uint64_t cnt = get_noc_addr(e >> 16, e & 0xffff, counters + (slot * G + p) * 4);
                    hdr->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{dst, cnt, 1, true}, bytes);
                } else {
                    hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
                }
                conn.wait_for_empty_write_slot();
                conn.send_current_slot_non_blocking(src, bytes, reinterpret_cast<uint32_t>(hdr));
#endif
                if (last_of_row) {
                    if (sig_en) {
                        send_hdr(sig_hdr);
                    }
                    if (up_en) {
                        noc_semaphore_inc(get_noc_addr(up_xy >> 16, up_xy & 0xffff, counters + 4), 1);
                    }
                }
                --chunks_left;
                if (++unflushed == group || chunks_left == 0) {
                    noc_async_writes_flushed();
                    cb_pop_front(cb, run_pages * unflushed);
                    unflushed = 0;
                }
            });
    }
    if (relay_en) {  // my sibling's rows may outlast mine
        while (relayed < link_rows) {
            pump_relay();
        }
        noc_semaphore_inc(get_noc_addr(reinterpret_cast<uint32_t>(relay_word)), 0u - link_rows);
    }
    if (gate_en) {  // re-arm
        noc_semaphore_wait_min(gate_word, link_rows);
        noc_semaphore_inc(get_noc_addr(reinterpret_cast<uint32_t>(gate_word)), 0u - link_rows);
    }
    conn.close();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
