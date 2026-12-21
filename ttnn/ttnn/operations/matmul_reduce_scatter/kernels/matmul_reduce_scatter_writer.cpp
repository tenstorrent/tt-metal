// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — writer (RISCV_0, NoC1). Two roles, selected by the MRS_PORT define.
//
// Matmul core (grid row i, grid column j):
//   load_w_block  per round: the round's W column (Kt x COL_UNIT tiles, bf8_b, consumed in K blocks of KB). One core
//                 of the column (staggered: row j mod rows) reads it from DRAM and multicasts it down the column
//                 (kernel_lib Mcast, fixed sender, handshake: cb_weight_block slots are reused). Column unit r*MM_COLS + j of the transport list -> (step t,
//                 half column c, direction d) -> global column of block (s - sign_d (1 + t)) mod G.
//   last round    last-round balance: a column computing a row piece of an extra unit gets that unit's W column too.
//                 Piece 0's sender reads it from DRAM (its own last round) and tells the other pieces' senders (program
//                 semaphore); each copies it from piece 0's sender's L1 (the same CB slot: same round index, same CB
//                 pushes before it) and multicasts it down its column as usual, instead of reading the same single-bank
//                 column from DRAM again. Raw semaphore + L1 read: the Mcast helper links one sender to its own group
//                 only. Measured (Perf 2 last_round_balance_v2): relay vs a second DRAM read per piece (Perf 1: slowest
//                 regressed) and vs prefetching it early into a spare 104 KB buffer (regressed W-bound shapes,
//                 +2 .. +5.6 us).
//
// Port core (direction d, link l), chip s:
//   ready_fence   one header-only increment to the port that writes into this chip over my link (port (-d, l) of chip
//                 s + d), then wait for mine (the next chip has started this call) before the first data packet.
//   send_strip    steps 0 .. G-2: each strip as packets of `packet_tiles` straight into the downstream chip's L1 (L1
//                 landing): relay strips into slot g % S of the downstream port's landed ring, the own-block strips
//                 (step G-2) into slot g - relay of the downstream final core's landed CB (all resident). The landed CB
//                 is the first CB on every spare-column core, so its base is the same on every port and final core of
//                 every chip: I take it from my own CB interface. The last packet of every `inc_every`-th strip (and
//                 of each stream's last strip) is a fused write + increment of the receiver's arrival counter.
//   slot credits  relay strip g >= S overwrites strip g - S: it waits for credit g - S + 1. The downstream port reports
//                 each landed strip its add has consumed to ITS sibling (1 - d, l), whose connection runs back to this
//                 chip; that writer forwards the count as a header-only atomic increment into my credit counter. So
//                 every port writer (service(), polled in every wait) also reports its own consumed landed strips to
//                 its sibling and forwards its sibling's reports to its ready port (the sibling's upstream).
//   (the own block, step G-1, is the downstream final cores' work: the sender counts its strips on their counters)
// Final core (direction d, link l) — MRS_FINAL:
//   store_strip   step G-1 (own block): the strip's summed tiles into the output column, in chunks of `chunk` tiles as
//                 the add packs them. An output column sits in one DRAM bank (its row stride is a whole number of bank
//                 rounds), so a strip is writes to one NoC endpoint at a constant address stride: one set_state per
//                 strip, then the stateful one-packet issue (checked per strip; per-page writes otherwise).
//   rearm         wait for every arrival increment of this call, decrement the counter by that many (never set),
//                 zero my progress flags: every global counter and flag is back at 0 for the next call / trace replay.
//
// Raw fabric sender (WorkerToFabricEdmSender, packet headers) copied from ttnn/ttnn/operations/examples/
// fabric_reduce_scatter (_PORT_SENDER): kernel_lib/ccl has no sender with this landing layout, fused increments
// every N strips, or slot credits forwarded over the opposite direction's connection; the Mcast helper covers on-chip
// multicast only. L1 landing (Perf 2, l1_landing): removes the 23.6 MB per chip of landing DRAM traffic (router writes +
// landed reads) that stalled the W column reads from round ~9; measured on glm53_dense_ffn_down_packed2 (harness,
// fastest / slowest chip): 211.5 / 227.9 -> 197.6 / 203.4 us.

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

// Ablation switches (measurement only, /perf-measure; MRS_ABLATE in the host environment): each stubs one payload and
// keeps its synchronization (CB pushes, handshakes, counters, flushes, loop trip counts). The output is garbage.
#if defined(MRS_ABL_W_DRAM)
constexpr bool kAblWDram = true;
#else
constexpr bool kAblWDram = false;
#endif
#if defined(MRS_ABL_W_MCAST)
constexpr bool kAblWMcast = true;
#else
constexpr bool kAblWMcast = false;
#endif
#if defined(MRS_ABL_FABRIC)
constexpr bool kAblFabric = true;
#else
constexpr bool kAblFabric = false;
#endif
#if defined(MRS_ABL_STORE)
constexpr bool kAblStore = true;
#else
constexpr bool kAblStore = false;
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
    constexpr uint32_t wave = get_compile_time_arg_val(9);  // round-0 wave rounds (compute computes the same R)
    constexpr uint32_t relay_sem_id = get_compile_time_arg_val(10);
    constexpr auto w_args = TensorAccessorArgs<11>();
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
    const uint32_t last_idx = get_arg_val<uint32_t>(a++);  // transport index of my last round (a row piece or plain)
    // Last-round W relay (my column's sender only): 1 = piece 0 of a split unit: after reading my last W column from
    // DRAM, tell the other pieces' senders (relay_n of them) it is in my L1; 2 = another piece: my last W column comes
    // from piece 0's sender (L1 -> L1, the same CB slot: both columns are in the same round) once it tells me.
    const uint32_t relay_mode = get_arg_val<uint32_t>(a++);
    const uint32_t relay_n = get_arg_val<uint32_t>(a++);
    const size_t relay_args = a;
    volatile tt_l1_ptr uint32_t* relay_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(relay_sem_id));

    const uint32_t w_tile_bytes = get_tile_size(cb_weight_block);
    const auto wgt = TensorAccessor(w_args, w_addr, w_tile_bytes);
    Noc noc;

    auto column_of = [&](uint32_t r) {
        const uint32_t idx = r + 1 == rounds ? last_idx : r * mm_cols + col_j;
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

    auto src_k_of = [&](uint32_t k) {
        uint32_t src_k = k;
        if constexpr (run > 0) {
            const uint32_t kl = k % KB;
            src_k = k - kl + (kl / run) + num_banks * (kl % run);
        }
        return src_k;
    };
    // Round-0 wave (wave = R > 1, same R as compute): compute consumes rounds 0..R-1 K block by K block across the R
    // rounds, so their W goes out K-major: one block per K block b holding K block b of each of the R columns (R x KB
    // tiles, R DRAM banks read together), one multicast each; compute pops it after the K block, so round R's column
    // can be read as soon as K block 0 is done. Measured (Perf 2 round0_wave, zones): the wave's W blocks land at
    // 10.8 / 19.3 / 28.0 us vs whole columns at 12.6 / 22.8 / 29.8 us, ahead of the band's K blocks.
    constexpr uint32_t num_kblocks = Kt / KB;
    const uint32_t R = (wave > 1 && num_kblocks > 1) ? (rounds < wave ? rounds : wave) : 1;
    const uint32_t r_first = R > 1 ? R : 0;

    // One multicast per round: the whole Kt x COL_UNIT column (compute still consumes it K block by K block). The CB
    // holds W_DEPTH rounds, so the sender runs ahead of compute and the DRAM read latency is hidden.
    if (mc.can_send()) {
        auto sender = mc.sender(noc);
        for (uint32_t b = 0; R > 1 && b < num_kblocks; ++b) {
            {
                MaybeDeviceZoneScope("MM-W-RESERVE");
                cb_reserve_back(cb_weight_block, R * KB);
            }
            const uint32_t l1 = get_write_ptr(cb_weight_block);
            {
                MaybeDeviceZoneScope("MM-W-RD");
                for (uint32_t r = 0; r < R && !kAblWDram; ++r) {
                    const uint32_t n = column_of(r);
                    for (uint32_t kk = 0; kk < KB; ++kk) {
                        noc_async_read_page(src_k_of(b * KB + kk) * Nt + n, wgt, l1 + (r * KB + kk) * w_tile_bytes);
                    }
                }
                noc_async_read_barrier();
            }
            {
                MaybeDeviceZoneScope("MM-W-MCAST");
                sender.send(l1, l1, kAblWMcast ? 64u : R * KB * w_tile_bytes);
            }
            cb_push_back(cb_weight_block, R * KB);
        }
        for (uint32_t r = r_first; r < rounds; ++r) {
            const uint32_t n = column_of(r);
            {
                MaybeDeviceZoneScope("MM-W-RESERVE");  // back-pressure: compute still holds W_DEPTH rounds
                cb_reserve_back(cb_weight_block, Kt);
            }
            const uint32_t l1 = get_write_ptr(cb_weight_block);
            const bool last = r + 1 == rounds;
            if (relay_mode == 2 && last) {
                MaybeDeviceZoneScope("MM-W-RELAY");  // piece 0's sender has my W column in the same slot
                noc_semaphore_wait_min(relay_sem, 1);
                noc_semaphore_set(relay_sem, 0);
                if constexpr (!kAblWDram) {
                    const uint32_t px = get_arg_val<uint32_t>(relay_args);
                    const uint32_t py = get_arg_val<uint32_t>(relay_args + 1);
                    noc_async_read(get_noc_addr(px, py, l1), l1, Kt * w_tile_bytes);
                }
                noc_async_read_barrier();
            } else {
                MaybeDeviceZoneScope("MM-W-RD");  // the column's DRAM reads: issue + barrier
                for (uint32_t k = 0; k < Kt && !kAblWDram; ++k) {
                    noc_async_read_page(src_k_of(k) * Nt + n, wgt, l1 + k * w_tile_bytes);
                }
                noc_async_read_barrier();
            }
            if (relay_mode == 1 && last) {
                for (uint32_t k = 0; k < relay_n; ++k) {
                    const uint32_t px = get_arg_val<uint32_t>(relay_args + 2 * k);
                    const uint32_t py = get_arg_val<uint32_t>(relay_args + 2 * k + 1);
                    noc_semaphore_inc(get_noc_addr(px, py, get_semaphore(relay_sem_id)), 1);
                }
            }
            {
                MaybeDeviceZoneScope("MM-W-MCAST");  // handshake + multicast down the column
                sender.send(l1, l1, kAblWMcast ? 64u : Kt * w_tile_bytes);
            }
            cb_push_back(cb_weight_block, Kt);
        }
        noc_async_atomic_barrier();  // the relay notifies have left
    } else {
        auto receiver = mc.receiver(noc);
        for (uint32_t b = 0; R > 1 && b < num_kblocks; ++b) {
            {
                MaybeDeviceZoneScope("MM-W-RESERVE");
                cb_reserve_back(cb_weight_block, R * KB);
            }
            {
                MaybeDeviceZoneScope("MM-W-RECV");
                receiver.receive();
            }
            cb_push_back(cb_weight_block, R * KB);
        }
        for (uint32_t r = r_first; r < rounds; ++r) {
            {
                MaybeDeviceZoneScope("MM-W-RESERVE");
                cb_reserve_back(cb_weight_block, Kt);
            }
            {
                MaybeDeviceZoneScope("MM-W-RECV");
                receiver.receive();
            }
            cb_push_back(cb_weight_block, Kt);
        }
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
    constexpr uint32_t cb_sum_strip = get_compile_time_arg_val(0);  // every strip I send (step 0 copied, later added)
    constexpr uint32_t cb_landed_strip = get_compile_time_arg_val(1);  // its base = every spare core's landed CB base
    constexpr uint32_t strip_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t Ht = get_compile_time_arg_val(3);
    constexpr uint32_t G = get_compile_time_arg_val(4);
    constexpr uint32_t packets_per_strip = get_compile_time_arg_val(5);
    constexpr uint32_t packet_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t inc_every = get_compile_time_arg_val(7);
    constexpr uint32_t num_flags = get_compile_time_arg_val(8);
    constexpr uint32_t num_links = get_compile_time_arg_val(9);
    constexpr uint32_t ring_slots = get_compile_time_arg_val(10);  // S: the downstream port's landed ring
    constexpr uint32_t strips_per_step = Ht / num_links;
    constexpr uint32_t sent_strips = (G - 1) * strips_per_step;  // strips this port sends per call
    constexpr uint32_t relay_strips = (G - 2) * strips_per_step;  // ... the downstream port relays (the rest: its final)
    constexpr uint32_t total_incs = (relay_strips + inc_every - 1) / inc_every;  // what my upstream sends me
    constexpr uint32_t num_headers = packets_per_strip;
    // slot credits per call: one per relay strip that reuses a slot (strips S .. relay - 1 wait for them); my
    // downstream reports, and my sibling forwards, exactly as many (the same host plan on every chip)
    constexpr uint32_t credit_total = relay_strips > ring_slots ? relay_strips - ring_slots : 0;
    constexpr uint32_t num_credit_headers = 2;
    static_assert(ring_slots >= 1, "the downstream port's landed ring");

    size_t a = 0;
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ready_addr = get_arg_val<uint32_t>(a++);
    const uint32_t credit_addr = get_arg_val<uint32_t>(a++);  // my slot credits (from the downstream chip)
    const uint32_t fwd_addr = get_arg_val<uint32_t>(a++);     // my sibling's reports, to forward to my ready port
    const uint32_t flag_addr = get_arg_val<uint32_t>(a++);
    const uint32_t down_x = get_arg_val<uint32_t>(a++);  // downstream port (d, l): its ring and arrival counter
    const uint32_t down_y = get_arg_val<uint32_t>(a++);
    const uint32_t ready_x = get_arg_val<uint32_t>(a++);  // downstream port (-d, l): writes into this chip
    const uint32_t ready_y = get_arg_val<uint32_t>(a++);
    const uint32_t fin_x = get_arg_val<uint32_t>(a++);  // downstream final core (d, l): the own-block strips
    const uint32_t fin_y = get_arg_val<uint32_t>(a++);
    const uint32_t sib_x = get_arg_val<uint32_t>(a++);  // my sibling port (1 - d, l): I report to it
    const uint32_t sib_y = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));

    const uint32_t tile_bytes = get_tile_size(cb_sum_strip);
    const uint32_t strip_bytes = strip_tiles * tile_bytes;
    const uint32_t land_l1 = get_write_ptr(cb_landed_strip);  // never pushed here: the CB's base

    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
    for (uint32_t h = 0; h < num_headers; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    volatile tt_l1_ptr PACKET_HEADER_TYPE* credit_hdrs[num_credit_headers];
    if constexpr (credit_total > 0) {
        for (uint32_t h = 0; h < num_credit_headers; ++h) {
            credit_hdrs[h] = PacketHeaderPool::allocate_header();
            route_one_hop(credit_hdrs[h], dst_chip_id, dst_mesh_id);
        }
    }
    conn.open();

    // ---- slot credits: report (to my sibling) and forward (to my ready port) ----
    volatile tt_l1_ptr uint32_t* credits = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(credit_addr);
    volatile tt_l1_ptr uint32_t* fwd = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fwd_addr);
    const uint64_t ready_credit = get_noc_addr(ready_x, ready_y, credit_addr);
    const uint64_t sib_fwd = get_noc_addr(sib_x, sib_y, fwd_addr);
    uint32_t sum_popped = 0;    // strips I have sent (all came through cb_sum_strip)
    uint32_t reported = 0;      // my landed strips reported consumed
    uint32_t fwd_sent = 0;      // my sibling's reports forwarded
    uint32_t ch = 0;            // next credit header
    uint32_t ch_in_flight = 0;  // credit headers sent since the last flush (a header is rewritten only after one)
    // Landed strip k is consumed once my add has PUSHED sum strip sps + k (its pack follows the unpack of every landed
    // tile), counted from the CB (popped + waiting), not when I reach it: reporting at my own CB front would leave the
    // sum CB's depth out of the ring's slack and the chain deadlocks (each sender waits for a strip its downstream
    // holds behind the one it waits to send). The host checks S + sum depth > sps (op_design: L1 landing).
    auto service = [&]() {
        if constexpr (credit_total > 0) {
            if (reported < credit_total) {
                const uint32_t acked = get_cb_tiles_acked_ptr(cb_sum_strip)[0];
                const uint16_t waiting =
                    ((uint16_t)reg_read((uintptr_t)get_cb_tiles_received_ptr(cb_sum_strip))) - acked;
                uint32_t pushed = sum_popped + waiting / strip_tiles;
                pushed = pushed > strips_per_step ? pushed - strips_per_step : 0;
                pushed = pushed < credit_total ? pushed : credit_total;
                if (pushed > reported) {
                    noc_semaphore_inc(sib_fwd, pushed - reported);
                    reported = pushed;
                }
            }
            invalidate_l1_cache();
            const uint32_t have = *fwd;
            if (have == fwd_sent) {
                return;
            }
            if (ch_in_flight == num_credit_headers) {
                noc_async_writes_flushed();
                ch_in_flight = 0;
            }
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = credit_hdrs[ch];
            hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{ready_credit, have - fwd_sent, true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_non_blocking_from_address(
                reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
            ch = (ch + 1) % num_credit_headers;
            ++ch_in_flight;
            fwd_sent = have;
        }
    };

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
        {
            MaybeDeviceZoneScope("PORT-WR-WAIT-STRIP");
            while (credit_total > 0 && !cb_pages_available_at_front(cb_sum_strip, strip_tiles)) {
                service();
            }
            cb_wait_front(cb_sum_strip, strip_tiles);
        }
        if (credit_total > 0 && g >= ring_slots && g < relay_strips) {
            MaybeDeviceZoneScope("PORT-WR-WAIT-CREDIT");
            const uint32_t need = g - ring_slots + 1;
            WAYPOINT("CRDW");
            do {
                service();
                invalidate_l1_cache();
            } while (*credits < need);
            WAYPOINT("CRDD");
        }
        MaybeDeviceZoneScope("PORT-WR-SEND");
        const uint32_t src = get_read_ptr(cb_sum_strip);
        // Two increment streams, each on its own counter: the downstream port's relays, then its final core's strips.
        const bool to_final = g >= relay_strips;
        const uint32_t gs = to_final ? g - relay_strips : g;
        const uint32_t stream_len = to_final ? sent_strips - relay_strips : relay_strips;
        const bool inc_strip = ((gs + 1) % inc_every) == 0 || gs + 1 == stream_len;
        const uint64_t ctr = to_final ? fin_arrival : down_arrival;
        const uint32_t slot_l1 = land_l1 + (to_final ? gs : g % ring_slots) * strip_bytes;
        const uint32_t dst_x = to_final ? fin_x : down_x;
        const uint32_t dst_y = to_final ? fin_y : down_y;
        for (uint32_t q = 0; q < packets_per_strip; ++q) {
            const uint32_t first = q * packet_tiles;
            const uint32_t n = strip_tiles - first < packet_tiles ? strip_tiles - first : packet_tiles;
            const uint32_t bytes = n * tile_bytes;
            const uint64_t dst = get_noc_addr(dst_x, dst_y, slot_l1 + first * tile_bytes);
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[q];
            if constexpr (kAblFabric) {
                // Transport stubbed: only the arrival increments cross (header-only packets).
                if (inc_strip && q + 1 == packets_per_strip) {
                    hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{ctr, 1, true});
                    conn.wait_for_empty_write_slot();
                    conn.send_payload_flush_blocking_from_address(
                        reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
                }
                continue;
            }
            if (inc_strip && q + 1 == packets_per_strip) {
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{dst, ctr, 1, true}, bytes);
            } else {
                hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
            }
            service();
            conn.wait_for_empty_write_slot();
            conn.send_current_slot_non_blocking(src + first * tile_bytes, bytes, reinterpret_cast<uint32_t>(hdr));
        }
        noc_async_writes_flushed();  // headers and the strip have left L1
        ch_in_flight = 0;
        cb_pop_front(cb_sum_strip, strip_tiles);
        ++sum_popped;
    }

    // every report of this call made and every report of my sibling's forwarded before the connection closes
    if constexpr (credit_total > 0) {
        MaybeDeviceZoneScope("PORT-WR-FWD-TAIL");
        WAYPOINT("FWDW");
        while (reported < credit_total || fwd_sent < credit_total) {
            service();
        }
        WAYPOINT("FWDD");
    }
    noc_async_write_barrier();
    conn.close();

    // ---- rearm ----
    {
        MaybeDeviceZoneScope("PORT-WR-REARM");
        volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);
        noc_semaphore_wait_min(arrived, total_incs);
        noc_semaphore_inc(get_noc_addr(arrival_addr), 0u - total_incs);
        if constexpr (credit_total > 0) {
            // exactly credit_total credits arrived (all before my last relay strip) and my sibling reported exactly
            // credit_total (all forwarded above): both counters back to 0 for the next call / trace replay
            noc_semaphore_inc(get_noc_addr(credit_addr), 0u - credit_total);
            noc_semaphore_inc(get_noc_addr(fwd_addr), 0u - credit_total);
        }
        noc_async_atomic_barrier();
        volatile tt_l1_ptr uint32_t* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag_addr);
        for (uint32_t i = 0; i < num_flags; ++i) {
            flags[i] = 0;
        }
    }
}


#else  // MRS_FINAL

// Final core (d, l): store_strip for the own block, then rearm. No fabric connection.
void kernel_main() {
    constexpr uint32_t cb_sum_strip = get_compile_time_arg_val(0);
    constexpr uint32_t strip_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t Ht = get_compile_time_arg_val(2);
    constexpr uint32_t inc_every = get_compile_time_arg_val(3);
    constexpr uint32_t out_row_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t num_flags = get_compile_time_arg_val(5);
    constexpr uint32_t num_links = get_compile_time_arg_val(6);
    constexpr auto out_args = TensorAccessorArgs<7>();
    constexpr uint32_t chunk = get_compile_time_arg_val(decltype(out_args)::next_compile_time_args_offset());
    // the host's word that a column stays in one bank at a constant stride (row width a multiple of the bank count)
    constexpr bool column_in_one_bank = get_compile_time_arg_val(decltype(out_args)::next_compile_time_args_offset() + 1);
    constexpr uint32_t strips_per_step = Ht / num_links;
    constexpr uint32_t total_incs = (strips_per_step + inc_every - 1) / inc_every;
    static_assert(strip_tiles % chunk == 0, "store chunks tile the strip");

    size_t a = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);
    const uint32_t flag_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_row0 = get_arg_val<uint32_t>(a++);
    const uint32_t out_col0 = get_arg_val<uint32_t>(a++);
    const uint32_t col_reversed = get_arg_val<uint32_t>(a++);  // West half: columns right to left
    const uint32_t l = get_arg_val<uint32_t>(a++);
    const uint32_t tile_bytes = get_tile_size(cb_sum_strip);
    const auto out = TensorAccessor(out_args, out_addr, tile_bytes);

    // Raw stateful NoC writes: no dataflow helper issues a strided one-endpoint write batch (measured Perf 1 store
    // microbenchmark, 40 x 2 KB into one bank: 39 ns per tile stateful vs 45 ns with noc_async_write_page).
    for (uint32_t cc = 0; cc < strips_per_step; ++cc) {
        const uint32_t c = cc * num_links + l;
        const uint32_t col = col_reversed ? out_col0 - c : out_col0 + c;
        const uint64_t a0 = out.get_noc_addr(out_row0 * out_row_tiles + col);
        const uint64_t a1 = out.get_noc_addr((out_row0 + 1) * out_row_tiles + col);
        const bool one_endpoint = column_in_one_bank && (a0 >> 32) == (a1 >> 32) && (uint32_t)a1 > (uint32_t)a0;
        const uint32_t stride = (uint32_t)a1 - (uint32_t)a0;
        {
            MaybeDeviceZoneScope("FIN-WR-WAIT-STRIP");
            cb_wait_front(cb_sum_strip, chunk);
        }
        MaybeDeviceZoneScope("FIN-WR-STORE");
        if (one_endpoint) {
            noc_async_write_one_packet_set_state(a0, tile_bytes);
        }
        for (uint32_t k0 = 0; k0 < strip_tiles; k0 += chunk) {
            cb_wait_front(cb_sum_strip, chunk);
            const uint32_t src = get_read_ptr(cb_sum_strip);
            for (uint32_t k = 0; k < chunk && !kAblStore; ++k) {
                if (one_endpoint) {
                    noc_async_write_one_packet_with_state(src + k * tile_bytes, (uint32_t)a0 + (k0 + k) * stride);
                } else {
                    noc_async_write_page((out_row0 + k0 + k) * out_row_tiles + col, out, src + k * tile_bytes);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_sum_strip, chunk);
        }
    }
    noc_async_write_barrier();
    {
        MaybeDeviceZoneScope("FIN-WR-REARM");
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

#endif  // MRS_FINAL

#endif  // MRS_PORT
