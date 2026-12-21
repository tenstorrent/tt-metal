// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — writer (RISCV_0, NoC1). Two roles, selected by the MRS_PORT define.
//
// Matmul core (grid row i, grid column j):
//   load_w_block  per round: the round's W column (Kt x COL_UNIT tiles, bf8_b, consumed in K blocks of KB). One core
//                 of the column (staggered: row (j + rows/2) mod rows, never an A-band sender) reads it from DRAM and
//                 multicasts it down the column (kernel_lib Mcast, fixed sender, handshake: cb_weight_block slots are
//                 reused). Column unit r*MM_COLS + j of the transport list -> (step t, half column c, direction d) ->
//                 global column of block (s - sign_d (1 + t)) mod G.
//                 Pipelined: the reads of round r + 1 go into the next W_DEPTH slot before round r is multicast. With
//                 Nt % num_banks == 0 a column is one bank at a constant stride: one set_state per NoC per round, then a
//                 two-register issue per tile (the TensorAccessor read per tile was the measured limit, ~67 cycles).
//                 Rounds >= W_DEPTH alternate tiles over NoC0 / NoC1 (DM_DYNAMIC_NOC); the first W_DEPTH rounds,
//                 read while the A band loads over NoC0, stay on NoC1. The multicast stays on NoC1.
//
// Port core (direction d, link l), chip s:
//   ready_fence   one header-only increment to the port that writes into this chip over my link (port (-d, l) of chip
//                 s + d), then wait for mine (the next chip has started this call) before the first data packet.
//   send_strip    steps 0 .. G-2: each 20-tile strip as packets of `packet_tiles` into the downstream chip's landing
//                 (same address on every chip). L1 landing (MRS_L1_LANDING): the strip's own slot for the call in the
//                 receiving core's landing CB (relay strips: the downstream port's; own-block strips: the downstream
//                 final core's). DRAM landing (the carve-out where those slots do not fit L1): the landing pages. The
//                 last packet of every `inc_every`-th strip (and of the last strip) is a fused write + increment of the
//                 receiving core's arrival counter.
//   (the own block, step G-1, is the downstream final cores' work: the sender counts its strips on their counters)
// Final core (direction d, link l) — MRS_FINAL:
//   notify        step G-1 (own block): per landed strip, set the landed flag (word = the unit's round; value = the
//                 strip's address in my L1 landing CB, or 1 with DRAM landing) on the 10 matmul cores of the grid
//                 column that computed it; they read their tiles, add + store their own units.
//   rearm         wait for every arrival increment of this call, decrement the counter by that many (never set),
//                 zero my progress flags: every global counter and flag is back at 0 for the next call / trace replay.
// Matmul core, after its W rounds — store_own_units: each own + landed sum (2 tiles: my band rows of the unit's
//   output column) as compute pushes it; order[slot] (written by the reader) names the unit's round.
//
// Raw fabric sender (WorkerToFabricEdmSender, packet headers) copied from ttnn/ttnn/operations/examples/
// fabric_reduce_scatter (_PORT_SENDER): kernel_lib/ccl has no sender with this landing layout and fused increments
// every N strips; the Mcast helper covers on-chip multicast only.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#ifndef MRS_PORT
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#else
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#endif

// Stage zones: opt-in (MRS_STAGE_ZONES=1 in the host environment adds the define). Always on, the per-round and
// per-strip zones overflow the device profiler's buffer and the whole-op measurement loses programs.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_STAGE_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

#ifndef MRS_PORT

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_weight_block = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t KB = get_compile_time_arg_val(2);
    constexpr uint32_t Nt = get_compile_time_arg_val(3);
    constexpr uint32_t Ht = get_compile_time_arg_val(4);
    constexpr uint32_t Bt = get_compile_time_arg_val(5);
    constexpr uint32_t G = get_compile_time_arg_val(6);
    constexpr uint32_t mm_cols = get_compile_time_arg_val(7);
    constexpr uint32_t num_banks = get_compile_time_arg_val(8);
    constexpr uint32_t W_DEPTH = get_compile_time_arg_val(9);  // W rounds the CB holds
    constexpr uint32_t cb_sum_unit = get_compile_time_arg_val(10);
    constexpr uint32_t out_row_tiles = get_compile_time_arg_val(11);
    constexpr uint32_t m_band = get_compile_time_arg_val(12);
    constexpr uint32_t order_off = get_compile_time_arg_val(13);
    constexpr auto w_args = TensorAccessorArgs<14>();
    constexpr auto out_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    // Same K permutation as the A band (reader): K block position run * m + q holds k = m + B q.
    constexpr uint32_t run = (KB % num_banks == 0 && Kt % num_banks == 0) ? KB / num_banks : 0;
    constexpr auto mc = McastArgs<
        get_named_compile_time_arg_val("wgt_ct_offset"),
        get_named_compile_time_arg_val("wgt_rt_offset")>();
    size_t a = 0;
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t s = get_arg_val<uint32_t>(a++);  // my position on the ring
    const uint32_t col_j = get_arg_val<uint32_t>(a++);
    const uint32_t rounds = get_arg_val<uint32_t>(a++);
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_row0 = get_arg_val<uint32_t>(a++);  // first output tile row of my band
    const uint32_t n_own = get_arg_val<uint32_t>(a++);  // own-block units: my last n_own rounds
    const uint32_t lflag_addr = get_arg_val<uint32_t>(a++);  // order[slot] (the unit's round) at word order_off

    const uint32_t w_tile_bytes = get_tile_size(cb_weight_block);
    const auto wgt = TensorAccessor(w_args, w_addr, w_tile_bytes);
    Noc noc;

    auto column_of = [&](uint32_t r) {
        const uint32_t idx = r * mm_cols + col_j;
        const uint32_t t = idx / (2 * Ht);
        const uint32_t rem = idx - t * 2 * Ht;
        const uint32_t c = rem >> 1;
        const uint32_t d = rem & 1;
        // East half (d = 0) of block (s - 1 - t), West half (d = 1) of block (s + 1 + t), mod G. The East half walks
        // its columns left to right, the West half right to left: output column c and Bt - 1 - c sit in different
        // DRAM banks (Bt is a multiple of the bank count), so the two halves' reads and stores never share a bank.
        const uint32_t blk = d == 0 ? (s + 2 * G - 1 - t) % G : (s + 1 + t) % G;
        return blk * Bt + (d == 0 ? c : Bt - 1 - c);
    };

    // One multicast per round: the whole Kt x COL_UNIT column (compute still consumes it K block by K block). The CB
    // holds W_DEPTH rounds, so the sender runs ahead of compute and the DRAM read latency is hidden. Every core's
    // cb_weight_block advances one Kt slot per round in lockstep, so slot(q) is the same L1 address on the sender and
    // on every receiver (the multicast lands where each receiver reserved round q).
    static_assert(W_DEPTH >= 2, "read-ahead needs two W slots");
    if (mc.can_send()) {
        auto sender = mc.sender(noc);
        const uint32_t slot_bytes = Kt * w_tile_bytes;
        const uint32_t base = get_write_ptr(cb_weight_block);
        auto slot = [&](uint32_t q) { return base + (q % W_DEPTH) * slot_bytes; };
        auto src_k_of = [&](uint32_t k) {
            uint32_t src_k = k;
            if constexpr (run > 0) {
                const uint32_t kl = k % KB;
                src_k = k - kl + (kl / run) + num_banks * (kl % run);
            }
            return src_k;
        };
        auto read_round = [&](uint32_t q) {
            MaybeDeviceZoneScope("MM-W-SND-DRAM");
            const uint32_t n = column_of(q);
            const uint32_t dst = slot(q);
#if !defined(MRS_ABL_WREAD)  // ablation stub (MRS_ABLATE, measurement only)
            if constexpr (Nt % num_banks == 0) {
                // Column n: pages k * Nt + n, all in bank n % num_banks at a constant stride. The bank's NoC
                // coordinate depends on the NoC, so each NoC's state comes from get_noc_addr(.., noc).
                const uint64_t a0 = wgt.get_noc_addr(n, 0, 0);
                const uint32_t stride = static_cast<uint32_t>(wgt.get_noc_addr(Nt + n, 0, 0) - a0);
                const uint32_t lo = static_cast<uint32_t>(a0);
                noc_async_read_one_packet_set_state(a0, w_tile_bytes, 0, 0);
                noc_async_read_one_packet_set_state(wgt.get_noc_addr(n, 0, 1), w_tile_bytes, 0, 1);
                const uint32_t split = q < W_DEPTH ? 0u : 1u;  // first W_DEPTH rounds: NoC1 only
                for (uint32_t k = 0; k < Kt; ++k) {
                    const uint8_t rn = split ? static_cast<uint8_t>(k & 1u) : uint8_t{1};
                    noc_async_read_one_packet_with_state<true>(lo + src_k_of(k) * stride, dst + k * w_tile_bytes, 0, rn);
                }
            } else {
                for (uint32_t k = 0; k < Kt; ++k) {
                    noc_async_read_page(src_k_of(k) * Nt + n, wgt, dst + k * w_tile_bytes, 0, 1);
                }
            }
#else
            (void)n; (void)dst;
#endif
        };
        auto read_wait = [&]() {
            MaybeDeviceZoneScope("MM-W-SND-RDWAIT");
            noc_async_read_barrier(0);
            noc_async_read_barrier(1);
        };
        cb_reserve_back(cb_weight_block, Kt);
        read_round(0);
        read_wait();
        for (uint32_t r = 0; r < rounds; ++r) {
            const bool ahead = r + 1 < rounds;
            if (ahead) {
                {
                    MaybeDeviceZoneScope("MM-W-SND-RESERVE");
                    cb_reserve_back(cb_weight_block, 2 * Kt);  // slots r and r + 1
                }
                noc_async_writes_flushed();  // slot r + 1 == slot r + 1 - W_DEPTH: its multicast has left L1
                read_round(r + 1);
            }
#if !defined(MRS_ABL_WMCAST)  // ablation stub (MRS_ABLATE, measurement only)
            {
                MaybeDeviceZoneScope("MM-W-SND-MCAST");
                // CallerManaged: the source slot is not rewritten before the noc_async_writes_flushed() above (the
                // kernel_lib Guard fence is a trid flush, which DM_DYNAMIC_NOC rejects).
                sender.template send<SourceL1Guard::CallerManaged>(slot(r), slot(r), slot_bytes);
            }
#endif
            cb_push_back(cb_weight_block, Kt);
            if (ahead) {
                read_wait();
            }
        }
        noc_async_writes_flushed();
    } else {
        auto receiver = mc.receiver(noc);
        for (uint32_t r = 0; r < rounds; ++r) {
            {
                MaybeDeviceZoneScope("MM-W-RCV-RESERVE");
                cb_reserve_back(cb_weight_block, Kt);
            }
#if !defined(MRS_ABL_WMCAST)  // ablation stub (MRS_ABLATE, measurement only)
            {
                MaybeDeviceZoneScope("MM-W-RCV-WAIT");
                receiver.receive();
            }
#endif
            cb_push_back(cb_weight_block, Kt);
        }
    }

    // ---- store_own_units (final_tail mm-final): own + landed partial sum of my own-block units -> the output ----
    if (n_own > 0) {
        const uint32_t out_tile_bytes = get_tile_size(cb_sum_unit);
        const auto out = TensorAccessor(out_args, out_addr, out_tile_bytes);
        for (uint32_t u = 0; u < n_own; ++u) {
            {
                MaybeDeviceZoneScope("MM-OWN-WAIT-SUM");
                cb_wait_front(cb_sum_unit, m_band);
            }
            MaybeDeviceZoneScope("MM-OWN-STORE");
            const uint32_t src = get_read_ptr(cb_sum_unit);
            invalidate_l1_cache();
            const uint32_t r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lflag_addr)[order_off + u];
            const uint32_t col = column_of(r) - s * Bt;  // the own block is block s
            for (uint32_t row = 0; row < m_band; ++row) {
                noc_async_write_page((out_row0 + row) * out_row_tiles + col, out, src + row * out_tile_bytes);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_sum_unit, m_band);
        }
        noc_async_write_barrier();
    }
}

#else  // MRS_PORT

#ifndef MRS_FINAL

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
    constexpr uint32_t cb_pass_strip = get_compile_time_arg_val(0);
    constexpr uint32_t cb_sum_strip = get_compile_time_arg_val(1);
    constexpr uint32_t strip_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t Ht = get_compile_time_arg_val(3);
    constexpr uint32_t G = get_compile_time_arg_val(4);
    constexpr uint32_t packets_per_strip = get_compile_time_arg_val(5);
    constexpr uint32_t packet_tiles = get_compile_time_arg_val(6);
    // Fused arrival increments, one per `inc_*` strips of a stream (and on its last strip). Each one stalls the
    // receiving router until its write has landed (~0.31 us of link time each, measured on the Galaxy row): the relay
    // stream (consumed a whole step later) takes a sparse interval, the final stream (consumed as it lands) a dense one.
    constexpr uint32_t inc_relay = get_compile_time_arg_val(7);
    constexpr uint32_t land_page_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t num_flags = get_compile_time_arg_val(9);
    constexpr uint32_t num_links = get_compile_time_arg_val(10);
    constexpr uint32_t inc_final = get_compile_time_arg_val(11);
#if !defined(MRS_L1_LANDING)
    constexpr auto land_args = TensorAccessorArgs<12>();
#endif
    constexpr uint32_t strips_per_step = Ht / num_links;
    constexpr uint32_t sent_strips = (G - 1) * strips_per_step;  // strips this port sends per call
    constexpr uint32_t relay_strips = (G - 2) * strips_per_step;  // ... the downstream port relays (the rest: its final)
    constexpr uint32_t total_incs = (relay_strips + inc_relay - 1) / inc_relay;  // what my upstream sends me
    constexpr uint32_t num_headers = packets_per_strip;

    size_t a = 0;
    const uint32_t landing_addr = get_arg_val<uint32_t>(a++);
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ready_addr = get_arg_val<uint32_t>(a++);
    const uint32_t flag_addr = get_arg_val<uint32_t>(a++);
    const uint32_t land_base = get_arg_val<uint32_t>(a++);
    const uint32_t down_x = get_arg_val<uint32_t>(a++);  // downstream port (d, l): its arrival counter
    const uint32_t down_y = get_arg_val<uint32_t>(a++);
    const uint32_t ready_x = get_arg_val<uint32_t>(a++);  // downstream port (-d, l): writes into this chip
    const uint32_t ready_y = get_arg_val<uint32_t>(a++);
    const uint32_t fin_x = get_arg_val<uint32_t>(a++);  // downstream final core (d, l): the own-block strips
    const uint32_t fin_y = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));

    const uint32_t tile_bytes = get_tile_size(cb_sum_strip);
#if defined(MRS_L1_LANDING)
    // One landing CB on the ports (relay stream; cb_landed_strip / cb_sum_strip view it) and the final cores (final
    // stream), first in the program's CB list: the same address on both core sets and on every chip, so my own view
    // of it (read before any pop) is the peer's address.
    const uint32_t land_l1 = get_read_ptr(cb_sum_strip);
    (void)landing_addr;
    (void)land_base;
#else
    const auto landing = TensorAccessor(land_args, landing_addr, land_page_bytes);
#endif

    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
    for (uint32_t h = 0; h < num_headers; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    conn.open();

    // ---- ready_fence ----
    {
        MaybeDeviceZoneScope("PORT-WR-FENCE");
        hdrs[0]->to_noc_unicast_atomic_inc(
            NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        noc_semaphore_wait_min(ready, 1);
        noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
        noc_async_atomic_barrier();
    }

    // ---- send_strip: steps 0 .. G-2 ----
    const uint64_t down_arrival = get_noc_addr(down_x, down_y, arrival_addr);
    const uint64_t fin_arrival = get_noc_addr(fin_x, fin_y, arrival_addr);
    for (uint32_t g = 0; g < sent_strips; ++g) {
        const uint32_t cb = g < strips_per_step ? cb_pass_strip : cb_sum_strip;
        {
            MaybeDeviceZoneScope("PORT-WR-WAIT-STRIP");
            cb_wait_front(cb, strip_tiles);
        }
        MaybeDeviceZoneScope("PORT-WR-SEND");
        const uint32_t src = get_read_ptr(cb);
        // Two increment streams, each on its own counter: the downstream port's relays, then its final core's strips.
        const bool to_final = g >= relay_strips;
        const uint32_t gs = to_final ? g - relay_strips : g;
        const uint32_t stream_len = to_final ? sent_strips - relay_strips : relay_strips;
        const uint32_t inc_every = to_final ? inc_final : inc_relay;
        const bool inc_strip = ((gs + 1) % inc_every) == 0 || gs + 1 == stream_len;
        const uint64_t ctr = to_final ? fin_arrival : down_arrival;
        for (uint32_t q = 0; q < packets_per_strip; ++q) {
            const uint32_t first = q * packet_tiles;
            const uint32_t n = strip_tiles - first < packet_tiles ? strip_tiles - first : packet_tiles;
            const uint32_t bytes = n * tile_bytes;
#if defined(MRS_L1_LANDING)
            const uint32_t land_off = land_l1 + (gs * strip_tiles + first) * tile_bytes;
            const uint64_t dst = to_final ? get_noc_addr(fin_x, fin_y, land_off) : get_noc_addr(down_x, down_y, land_off);
#else
            const uint64_t dst = landing.get_noc_addr(land_base + g * packets_per_strip + q, 0, 0);
#endif
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[q];
#if defined(MRS_ABL_SEND)  // ablation stub (MRS_ABLATE, measurement only): increments only, no payload
            (void)dst; (void)bytes;
            if (inc_strip && q + 1 == packets_per_strip) {
                hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{ctr, 1, true});
                conn.wait_for_empty_write_slot();
                conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
            }
#else
            if (inc_strip && q + 1 == packets_per_strip) {
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{dst, ctr, 1, true}, bytes);
            } else {
                hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
            }
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(src + first * tile_bytes, bytes, reinterpret_cast<uint32_t>(hdr));
#endif
        }
        noc_async_writes_flushed();  // headers and the strip have left L1
        cb_pop_front(cb, strip_tiles);
    }

    noc_async_write_barrier();
    conn.close();

    // ---- rearm ----
    {
        MaybeDeviceZoneScope("PORT-WR-REARM");
        volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);
        noc_semaphore_wait_min(arrived, total_incs);
        noc_semaphore_inc(get_noc_addr(arrival_addr), 0u - total_incs);
        noc_async_atomic_barrier();
        volatile tt_l1_ptr uint32_t* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag_addr);
        for (uint32_t i = 0; i < num_flags; ++i) {
            flags[i] = 0;
        }
    }
}


#else  // MRS_FINAL

// Final core (d, l) — final_tail mm-final: landing notifier for the own block, then rearm. No fabric connection.
// The upstream port's own-block strips land in my landing pages and count on my arrival counter; per strip, once the
// counter covers it, set the landed flag (word = the unit's round) on the 10 matmul cores of the grid column that
// computed it: each adds the landed partial sum to its own unit and stores the result.
void kernel_main() {
    constexpr uint32_t Ht = get_compile_time_arg_val(0);
    constexpr uint32_t inc_every = get_compile_time_arg_val(1);
    constexpr uint32_t num_flags = get_compile_time_arg_val(2);
    constexpr uint32_t num_links = get_compile_time_arg_val(3);
    constexpr uint32_t mm_rows = get_compile_time_arg_val(4);
    constexpr uint32_t mm_cols = get_compile_time_arg_val(5);
    constexpr uint32_t G = get_compile_time_arg_val(6);
    constexpr uint32_t cb_land = get_compile_time_arg_val(7);  // L1 landing: the upstream port's own-block strips
    constexpr uint32_t strip_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t strips_per_step = Ht / num_links;
    constexpr uint32_t total_incs = (strips_per_step + inc_every - 1) / inc_every;
    constexpr uint32_t final_first = (G - 1) * 2 * Ht;

    size_t a = 0;
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);
    const uint32_t flag_addr = get_arg_val<uint32_t>(a++);
    const uint32_t lflag_addr = get_arg_val<uint32_t>(a++);
    const uint32_t d = get_arg_val<uint32_t>(a++);
    const uint32_t l = get_arg_val<uint32_t>(a++);
    uint32_t mm_x[mm_cols], mm_y[mm_rows];
    for (uint32_t j = 0; j < mm_cols; ++j) {
        mm_x[j] = get_arg_val<uint32_t>(a++);
    }
    for (uint32_t q = 0; q < mm_rows; ++q) {
        mm_y[q] = get_arg_val<uint32_t>(a++);
    }
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);
#if defined(MRS_L1_LANDING)
    const uint32_t land_l1 = get_write_ptr(cb_land);  // strip cc at land_l1 + cc x strip_bytes (no producer here)
#else
    (void)cb_land;
    (void)strip_bytes;
#endif

    for (uint32_t cc = 0; cc < strips_per_step; ++cc) {
        const uint32_t c = cc * num_links + l;
        const uint32_t idx = final_first + 2 * c + d;
        const uint32_t j = idx % mm_cols;
        const uint32_t r = idx / mm_cols;
        {
            MaybeDeviceZoneScope("FIN-NT-WAIT-LANDED");
            noc_semaphore_wait_min(arrived, cc / inc_every + 1);
        }
        // the landed flag for round r on the 10 cores of the grid column (unicast inline writes: a column multicast
        // of the flag, noc_semaphore_set_multicast from this DM_DYNAMIC_NOC kernel, never landed and hung the op)
        // L1 landing: the flag's value is the strip's address in my L1 (non-zero): each matmul core reads its tiles
        // from there. DRAM landing: 1 (the matmul cores read the landing pages).
#if defined(MRS_L1_LANDING)
        const uint32_t lval = land_l1 + cc * strip_bytes;
#else
        const uint32_t lval = 1;
#endif
        for (uint32_t q = 0; q < mm_rows; ++q) {
            noc_inline_dw_write(get_noc_addr(mm_x[j], mm_y[q], lflag_addr + 4 * r), lval);
        }
    }
    noc_async_write_barrier();
    {
        MaybeDeviceZoneScope("FIN-WR-REARM");
        noc_semaphore_wait_min(arrived, total_incs);
        noc_semaphore_inc(get_noc_addr(arrival_addr), 0u - total_incs);
        noc_async_atomic_barrier();
        volatile tt_l1_ptr uint32_t* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag_addr);
        for (uint32_t i = 0; i < num_flags; ++i) {
            flags[i] = 0;
        }
    }
}

#endif  // MRS_FINAL

#endif  // MRS_PORT
