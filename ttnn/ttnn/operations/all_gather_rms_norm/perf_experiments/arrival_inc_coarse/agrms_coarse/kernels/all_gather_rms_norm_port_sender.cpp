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

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "all_gather_rms_norm_chunk_walk.hpp"

using namespace tt::tt_fabric;

#ifdef AGR_INC_NOFLUSH
// DIAGNOSTIC ONLY (not correct: the increment may overtake the data it announces): upper bound of the flush stall.
constexpr bool INC_FLUSH = false;
#else
constexpr bool INC_FLUSH = true;
#endif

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
    constexpr uint32_t num_headers = group + 1;  // data ring + the ready header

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
    const uint32_t rows_per_inc = get_arg_val<uint32_t>(a++);  // arrival group: one increment per R rows per link
    const uint32_t stats_idx = a;  // n_stats x (x << 16 | y): stats core of rows [s*rps, (s+1)*rps)
    a += n_stats;

    const auto out = TensorAccessor(out_args, out_addr, page_bytes);
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);  // appended last
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
    for (uint32_t h = 0; h < num_headers; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_mcast(hdrs[h], dst_chip_id, dst_mesh_id, hops);
    }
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
    // Arrival group g = r / R lands on the stats core of the group's last row (the group's owner), in the owner's
    // local group slot g - (owner * rps) / R: counter word [slot][p]. Readers of the group's other rows poll it there.
    auto group_counter = [&](uint32_t r) -> uint64_t {
        const uint32_t g = r / rows_per_inc;
        uint32_t last = (g + 1) * rows_per_inc - 1;
        if (last >= rows) {
            last = rows - 1;
        }
        const uint32_t s = last / rows_per_stats;
        const uint32_t slot = g - (s * rows_per_stats) / rows_per_inc;
        const uint32_t e = get_arg_val<uint32_t>(stats_idx + s);
        constexpr uint32_t slot_words = (G + 3) & ~3u;  // 16 B slot stride: readers NoC-read a slot's G words
        return get_noc_addr(e >> 16, e & 0xffff, counters + (slot * slot_words + p) * 4);
    };
    {
        MaybeDeviceZoneScope("AGR-PS-DATA");
        uint32_t chunks_left = total;
        uint32_t h = 0, unflushed = 0;
#ifdef AGR_PACK
        // Packed packets (scatter writes of up to 4 in-bank pieces, run_pages tiles each, straddling rows): fewer,
        // fuller packets. The increment rides in a packet of <= 2 pieces (fused scatter + inc), else follows it as a
        // header-only packet (hdrs[group], free after the fence).
        for_each_own_packet(
            rows,
            GWt,
            Wt,
            p,
            num_banks,
            run_pages,
            link,
            num_links,
            rows_per_inc,
            [&](const uint32_t*,
                const uint32_t* out_pg,
                const uint32_t* ns,
                uint32_t k,
                uint32_t tiles,
                uint32_t inc_row) {
                cb_wait_front(cb, run_pages * (unflushed + 1));
                const uint32_t src = get_read_ptr(cb) + unflushed * chunk_bytes;
                const uint32_t bytes = tiles * page_bytes;
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
                h = (h + 1 == group) ? 0 : h + 1;
                const bool inc = inc_row < rows;
                const uint64_t cnt = inc ? group_counter(inc_row) : 0;
                bool separate_inc = false;
                if (k == 1) {
                    const uint64_t dst = out.get_noc_addr(out_pg[0], 0, 0);
                    if (inc) {
                        hdr->to_noc_fused_unicast_write_atomic_inc(
                            NocUnicastAtomicIncFusedCommandHeader{dst, cnt, 1, INC_FLUSH}, bytes);
                    } else {
                        hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
                    }
                } else if (inc && k == 2) {
                    hdr->to_noc_fused_unicast_scatter_write_atomic_inc(
                        NocUnicastScatterAtomicIncFusedCommandHeader{
                            {out.get_noc_addr(out_pg[0], 0, 0), out.get_noc_addr(out_pg[1], 0, 0)},
                            cnt,
                            {static_cast<uint16_t>(ns[0] * page_bytes)},
                            1,
                            INC_FLUSH},
                        bytes);
                } else {
                    uint64_t addrs[4];
                    uint16_t sizes[3];
                    for (uint32_t i = 0; i < k; ++i) {
                        addrs[i] = out.get_noc_addr(out_pg[i], 0, 0);
                        if (i + 1 < k) {
                            sizes[i] = static_cast<uint16_t>(ns[i] * page_bytes);
                        }
                    }
                    hdr->to_noc_unicast_scatter_write(
                        NocUnicastScatterCommandHeader(addrs, sizes, static_cast<uint8_t>(k)), bytes);
                    separate_inc = inc;
                }
                conn.wait_for_empty_write_slot();
                conn.send_current_slot_non_blocking(src, bytes, reinterpret_cast<uint32_t>(hdr));
                if (separate_inc) {
                    volatile tt_l1_ptr PACKET_HEADER_TYPE* ih = hdrs[group];
                    noc_async_writes_flushed();  // the previous send from this header has left
                    ih->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{cnt, 1, INC_FLUSH});
                    conn.wait_for_empty_write_slot();
                    conn.send_payload_flush_non_blocking_from_address(
                        reinterpret_cast<uint32_t>(ih), sizeof(PACKET_HEADER_TYPE));
                }
                --chunks_left;
                if (++unflushed == group || chunks_left == 0) {
                    noc_async_writes_flushed();
                    cb_pop_front(cb, run_pages * unflushed);
                    unflushed = 0;
                }
            });
#else
        for_each_own_chunk(
            rows,
            GWt,
            Wt,
            p,
            num_banks,
            run_pages,
            link,
            num_links,
            rows_per_inc,
            [&](uint32_t r, uint32_t, uint32_t out_page, uint32_t n, bool last_of_group) {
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
                if (last_of_group) {
                    const uint64_t cnt = group_counter(r);
                    hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{cnt, 1, INC_FLUSH});
                    conn.wait_for_empty_write_slot();
                    conn.send_payload_flush_non_blocking_from_address(
                        reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
                }
#else
                if (last_of_group) {
                    const uint64_t cnt = group_counter(r);
                    hdr->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{dst, cnt, 1, INC_FLUSH}, bytes);
                } else {
                    hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
                }
                conn.wait_for_empty_write_slot();
                conn.send_current_slot_non_blocking(src, bytes, reinterpret_cast<uint32_t>(hdr));
#endif
                --chunks_left;
                if (++unflushed == group || chunks_left == 0) {
                    noc_async_writes_flushed();
                    cb_pop_front(cb, run_pages * unflushed);
                    unflushed = 0;
                }
            });
#endif
    }
    conn.close();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
