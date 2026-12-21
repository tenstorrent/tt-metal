// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — writer (BRISC; NoC0 on the matmul cores, NoC1 on the port cores). Two roles, selected per kernel descriptor:
//
//   matmul core (default):
//     1. the weight feed: the band column's cores take turns (rotating kernel_lib mcast sender) reading the
//        column's n_c weight columns from DRAM, kw rows per round, and multicasting each round down the band
//        column. The weight stays resident in cb_w for all G steps (the compute never pops it until the end).
//        Perf 2 FAST START: the head (window round 0 in sub-rounds of 2, 2, 4 rows, then round 1) is read by the
//        round-0 sender alone, each sub-round multicast as soon as its reads land, so the first matmul waits for 2
//        weight rows; the rotating rounds follow.
//     2. per ring step t: t >= 1 hands the arrival slot t-1 (the upstream chip's chain sum, landed in place by the
//        fabric) to the compute once its trailer STAMP is there (then zeroes the stamp); t < G-1 waits for the packed
//        piece and bumps its port's flag word (the port pulls the piece from `finished`); t = G-1 writes its part of
//        the summed own piece to the output (OUTPUT ROUTING, Perf 2: tiles [0, w_out) from cb_out on NoC0, a subblock
//        at a time as the compute finishes them; the reader writes the last subblock on NoC1).
//
//   port core (MRS_PORT): the fabric sender of one (direction, link). Opens the connection, sends one `ready` to
//     the peer port that writes into this chip, waits for its own `ready` (no data before the downstream chip has
//     started this call), then sends every chunk of cb_port as ONE packet into the same matmul core's arrival slot t
//     on the downstream chip: a plain write of the piece + a 16 B trailer STAMP (MRS_STAMP_MAGIC + t).
//
// STAMPED ARRIVALS (Perf 2, port_stamp2; Perf 1 port_transport): a packet carries no atomic increment. A fused
//   write + increment makes the receiving router flush (wait for the ack of every earlier write) before it increments:
//   one stall per packet (blackhole-fabric.md rule 4; the isolated port bench: 65.1 -> 59.0 us for the op's 3 steps x
//   ~324 KiB per port). Instead the router's local write of a packet <= 16 KiB is ONE NoC burst (Blackhole
//   NOC_MAX_BURST_SIZE; host checks piece + stamp against it), whose bytes land in address order, so the core that
//   sees the trailer stamp sees the whole piece (the sparse_kv_dispatch "sequence stamps" pattern). Each arrival slot
//   is piece + 1 tile (the stamp's tile); the matmul core zeroes the stamp once seen, and the next call's packet can
//   only land after this program ends (the ports' ready fence), so every call starts with zero stamps (the staging is
//   created zeroed) and leaves them zero (trace-safe: no counter to re-arm).
//
// RAW FABRIC — helper limitation: kernel_lib's CCL egress (ttnn/cpp/ttnn/kernel_lib/ccl/ccl_helpers_dataflow.hpp)
// arms each fused write+inc channel with ONE payload size (arm_fused_write_inc(page_size, val), :451) and routes by
// 1-D hop distance (line_unicast_route_info_t, :298-306, "built on the LINEAR (1-D) fabric API", :108-110). This
// port sends per-core pieces of 4 or 6 tiles to many cores and routes by destination chip on the 2-D torus
// (fabric_set_unicast_route under ROUTING_MODE_2D), so the sender is the fabric_reduce_scatter example's raw
// WorkerToFabricEdmSender path (ttnn/ttnn/operations/examples/fabric_reduce_scatter/).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#ifdef MRS_PORT
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#else
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#endif

// Stage zones (permanent; see op_design.md "Perf lamps"). Compiled in when the host sets MRS_STAGE_ZONES (env var
// MRS_STAGE_ZONES=1): the per-step zones overflow the device profiler's buffer in the 600-call perf protocol
// (eval/ccl_perf.py), so whole-op measurements run without them and per-stage breakdowns with them.
#ifndef MaybeDeviceZoneScope
#ifdef MRS_STAGE_ZONES
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

constexpr uint32_t MRS_STAMP_MAGIC = 0x5E000000u;  // + slot index; never 0 (the cleared value)

#ifdef MRS_PORT

using namespace tt::tt_fabric;

inline void route_one_hop(volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint16_t chip_id, uint16_t mesh_id) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0))
    (void)fabric_set_unicast_route(hdr, chip_id, mesh_id);
#else
    (void)chip_id;
    (void)mesh_id;
    (void)fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr LowLatencyPacketHeader*>(hdr), static_cast<uint16_t>(1));
#endif
}

void kernel_main() {
    constexpr uint32_t cb_port = get_compile_time_arg_val(0);
    constexpr uint32_t chunk_tiles = get_compile_time_arg_val(1);  // tiles per cb_port chunk: piece_max + 1 (stamp)
    constexpr uint32_t group = get_compile_time_arg_val(2);
    constexpr uint32_t steps_sent = get_compile_time_arg_val(3);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t order_off = get_compile_time_arg_val(5);  // byte offset of order[] in the flags shard
    constexpr uint32_t chunk_bytes = chunk_tiles * tile_bytes;

    size_t a = 0;
    const uint32_t flags_addr = get_arg_val<uint32_t>(a++);    // this port's flags shard (per-core wake)
    const uint32_t arrival_base = get_arg_val<uint32_t>(a++);  // `arrival` slot 0 (same address on every chip)
    const uint32_t ready_sem = get_arg_val<uint32_t>(a++);     // global semaphore on the port cores
    const uint32_t peer_x = get_arg_val<uint32_t>(a++);        // the downstream chip's port that writes into me
    const uint32_t peer_y = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint32_t ncores = get_arg_val<uint32_t>(a++);
    const uint32_t cores_idx = a;  // per core: noc x, noc y, piece tiles
    a += 3 * ncores;
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);

    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[group];
    for (uint32_t h = 0; h < group; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    conn.open();
    {
        MaybeDeviceZoneScope("PORT-READY-FENCE");
        hdrs[0]->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(peer_x, peer_y, ready_sem), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem);
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(ready_sem), 0u - 1u);
        noc_async_atomic_barrier();
    }

    // Chunks arrive in the port reader's readiness order; order[pos mod 2 group] names each chunk's core.
    volatile tt_l1_ptr uint32_t* order = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags_addr + order_off);
    uint32_t rpos = 0, h = 0, unpopped = 0;
    for (uint32_t t = 0; t < steps_sent; ++t) {
        MaybeDeviceZoneScope("PORT-SEND-STEP");
        for (uint32_t k = 0; k < ncores; ++k) {
            cb_wait_front(cb_port, chunk_tiles * (unpopped + 1));
            invalidate_l1_cache();  // order[] is written by the port reader (NCRISC)
            const uint32_t c = order[4 * (rpos % (2 * group))];
            const uint32_t base = cores_idx + 3 * c;
            const uint32_t x = get_arg_val<uint32_t>(base);
            const uint32_t y = get_arg_val<uint32_t>(base + 1);
            const uint32_t tiles = get_arg_val<uint32_t>(base + 2);
            const uint32_t src = get_read_ptr(cb_port) + unpopped * chunk_bytes;
            const uint32_t bytes = tiles * tile_bytes;
            // arrival slot t of this core: piece + 1 tile (the stamp's), the trailer stamp right after the piece
            const uint64_t dst = get_noc_addr(x, y, arrival_base + t * (bytes + tile_bytes));
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + bytes) = MRS_STAMP_MAGIC + t;
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
            h = (h + 1 == group) ? 0 : h + 1;
            hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes + 16);
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(src, bytes + 16, reinterpret_cast<uint32_t>(hdr));
            ++unpopped;
            ++rpos;
            if (rpos % group == 0 || k + 1 == ncores) {
                noc_async_writes_flushed();
                cb_pop_front(cb_port, chunk_tiles * unpopped);
                unpopped = 0;
            }
        }
    }
    conn.close();
}

#else  // matmul core

using namespace dataflow_kernel_lib;

constexpr uint32_t w_head[] = {MRS_W_HEAD};  // FAST START: weight rows of the head's sub-rounds (host: _heads)
constexpr uint32_t head_sum(const uint32_t* a, uint32_t n) {
    uint32_t s = 0;
    for (uint32_t i = 0; i < n; ++i) {
        s += a[i];
    }
    return s;
}

void kernel_main() {
    constexpr uint32_t cb_w = get_compile_time_arg_val(0);
    constexpr uint32_t cb_fin = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t cb_arr = get_compile_time_arg_val(3);
    constexpr uint32_t kw = get_compile_time_arg_val(4);   // weight rows per multicast round
    constexpr uint32_t nkw = get_compile_time_arg_val(5);  // rounds (Kt / kw)
    constexpr uint32_t m_core = get_compile_time_arg_val(6);
    constexpr uint32_t Nt = get_compile_time_arg_val(7);
    constexpr uint32_t G = get_compile_time_arg_val(8);
    constexpr uint32_t mbox_sem_id = get_compile_time_arg_val(9);
    constexpr auto w_args = TensorAccessorArgs<10>();
    constexpr auto out_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto mc = McastArgs<
        get_named_compile_time_arg_val("wt_ct_offset"),
        get_named_compile_time_arg_val("wt_rt_offset")>();

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t n0 = get_arg_val<uint32_t>(2);            // first weight / output column of this core
    const uint32_t n_c = get_arg_val<uint32_t>(3);           // columns of this core
    const uint32_t row_in_block = get_arg_val<uint32_t>(4);  // first output tile row of this core
    const uint32_t port_x = get_arg_val<uint32_t>(5);
    const uint32_t port_y = get_arg_val<uint32_t>(6);
    const uint32_t port_flag = get_arg_val<uint32_t>(7);  // this core's flag word on its port (per-core wake)
    const uint32_t w_out = get_arg_val<uint32_t>(8);      // output routing: this RISC writes piece tiles [0, w_out)
    const uint32_t out_chunk = get_arg_val<uint32_t>(9);  // ... in chunks of out_chunk (the compute's push unit)

    const uint32_t w_tile = get_tile_size(cb_w);
    const uint32_t o_tile = get_tile_size(cb_out);
    const auto wacc = TensorAccessor(w_args, w_addr, w_tile);
    const auto out = TensorAccessor(out_args, out_addr, o_tile);
    const uint32_t w_round = kw * n_c;
    const uint32_t piece = m_core * n_c;
    Noc noc;

    // 1. Weight feed: rounds of kw rows x n_c columns, resident for the whole call. The band column's cores take
    //    turns (rotating sender, round b -> core b mod rows): the next round's sender reads DRAM while this round
    //    multicasts, so the weight load is spread over every core of the column instead of one issuing RISC.
    {
        MaybeDeviceZoneScope("W-FEED");
        auto tx = mc.sender(noc);
        auto rx = mc.receiver(noc);
        // FAST START (Perf 2): the HEAD — the first wh_rows weight rows (whole rounds) — is read by the round-0 sender
        // alone, in graduated sub-rounds (host: MRS_W_HEAD, e.g. 2, 2, 4, 8 rows), each multicast as soon as ITS reads
        // are done: one transaction id per sub-round, and the reads of sub-round i + 2 are issued right after sub-round
        // i's multicast, so the DRAM keeps the next sub-round queued while one is multicast. The window's first
        // matmul then waits for 2 weight rows instead of a whole round, and the head's rows still stream back to back
        // at the DRAM rate. After the head, the rotating rounds of kw rows run as before (rotation index 1, 2, ...:
        // the head is rotation round 0).
        constexpr uint32_t n_wh = sizeof(w_head) / sizeof(w_head[0]);
        constexpr uint32_t wh_rows = head_sum(w_head, n_wh);
        static_assert(wh_rows % kw == 0 && wh_rows >= kw && wh_rows <= nkw * kw && n_wh + 2 <= 15,
                      "head: whole rounds, trids 1..n_wh");
        constexpr uint32_t wh_rounds = wh_rows / kw;
        const uint32_t w_base = get_write_ptr(cb_w);  // whole-K resident CB: weight row k lands at w_base + k n_c tiles
        auto issue = [&](uint32_t row0, uint32_t rows) {
            for (uint32_t k = row0; k < row0 + rows; ++k) {
                const uint32_t page0 = k * Nt + n0;
                for (uint32_t j = 0; j < n_c; ++j) {
                    noc_async_read(wacc.get_noc_addr(page0 + j), w_base + (k * n_c + j) * w_tile, w_tile);
                }
            }
        };
        cb_reserve_back(cb_w, wh_rows * n_c);
        if (mc.should_send(0)) {
            uint32_t off[n_wh];
            uint32_t o = 0;
            for (uint32_t i = 0; i < n_wh; ++i) {
                off[i] = o;
                o += w_head[i];
            }
            for (uint32_t i = 0; i < n_wh && i < 2; ++i) {
                set_read_trid(noc, i + 1);
                issue(off[i], w_head[i]);
            }
            for (uint32_t i = 0; i < n_wh; ++i) {
                const uint32_t a = w_base + off[i] * n_c * w_tile;
                {
                    MaybeDeviceZoneScope("W-RD");
                    async_read_barrier_with_trid(noc, i + 1);
                }
                {
                    MaybeDeviceZoneScope("W-MC");
                    tx.send(a, a, w_head[i] * n_c * w_tile);
                }
                cb_push_back(cb_w, w_head[i] * n_c);
                if (i + 2 < n_wh) {
                    set_read_trid(noc, i + 3);
                    issue(off[i + 2], w_head[i + 2]);
                }
            }
            set_read_trid(noc, 0);
        } else {
            for (uint32_t i = 0; i < n_wh; ++i) {
                {
                    MaybeDeviceZoneScope("W-RX");
                    rx.receive(0);
                }
                cb_push_back(cb_w, w_head[i] * n_c);
            }
        }
        for (uint32_t b = wh_rounds; b < nkw; ++b) {
            const uint32_t q = b - wh_rounds + 1;  // rotation round (the head is round 0)
            cb_reserve_back(cb_w, w_round);
            const uint32_t w = get_write_ptr(cb_w);
            if (mc.should_send(q)) {
                issue(b * kw, kw);
                noc_async_read_barrier();
                tx.send(w, w, w_round * w_tile);
            } else {
                rx.receive(q);
            }
            cb_push_back(cb_w, w_round);
        }
    }

    // 2. Ring steps.
    const uint32_t arr_tile = get_tile_size(cb_arr);
    const uint64_t port_mbox = get_noc_addr(port_x, port_y, port_flag);
    for (uint32_t t = 0; t < G; ++t) {
        if (t >= 1) {
            MaybeDeviceZoneScope("ARRIVAL-WAIT");
            // arrival slot t-1 = piece + 1 tile; its trailer stamp sits right after the piece (lands last)
            cb_reserve_back(cb_arr, piece + 1);
            volatile tt_l1_ptr uint32_t* stamp =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_arr) + piece * arr_tile);
            noc_semaphore_wait(stamp, MRS_STAMP_MAGIC + (t - 1));
            *stamp = 0;  // re-armed for the next call (its packets land only after this program ends)
            cb_push_back(cb_arr, piece + 1);
        }
        if (t + 1 < G) {
            {
                MaybeDeviceZoneScope("PIECE-WAIT");
                cb_wait_front(cb_fin, piece);
            }
            noc_semaphore_inc(port_mbox, 1);
            cb_pop_front(cb_fin, piece);
        } else {
            // OUTPUT ROUTING (Perf 2): this RISC (NoC0) writes piece tiles [0, w_out) (row-major = subblock-major
            // order) in chunks of out_chunk tiles, each as soon as the compute pushes it (a subblock at a time: on the
            // early chain and the K-block-outer steps while the next subblock computes); the reader (NCRISC, NoC1)
            // writes the rest, the last subblock, from cb_out2.
            for (uint32_t c0 = 0; c0 < w_out; c0 += out_chunk) {
                {
                    MaybeDeviceZoneScope("OUT-WAIT");
                    cb_wait_front(cb_out, out_chunk);
                }
                MaybeDeviceZoneScope("OUT-WRITE");
                const uint32_t r = get_read_ptr(cb_out);
                for (uint32_t q = 0; q < out_chunk; ++q) {
                    const uint32_t idx = c0 + q, i = idx / n_c, j = idx % n_c;
                    noc_async_write(r + q * o_tile, out.get_noc_addr((row_in_block + i) * Nt + n0 + j), o_tile);
                }
                if (c0 + out_chunk < w_out) {
                    noc_async_writes_flushed();
                } else {
                    noc_async_write_barrier();
                }
                cb_pop_front(cb_out, out_chunk);
            }
        }
    }
}

#endif
