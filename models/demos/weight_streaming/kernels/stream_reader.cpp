// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The expert stream's group-core NCRISC (NOC1). Core J of a group (column C = J / HALF, row Y = J % HALF of the
// group's two columns of HALF rows) runs one non-blocking loop over these queues until all are done:
//   push_weights: compute order entry n (expert e, weight slot s): once slot s's current occupant is expert e, push its
//      gate/up to compute (CB 1, WGU tiles) when its first GU_PK packets have arrived, and its down (CB 3, WDN tiles)
//      when all PK have. Counts the pages compute has popped to mark each order entry's slot computed.
//   forward_packet: the occupant of each slot that goes on in direction d sends its packet u once it has arrived (the
//      slot's arrival word, fabric atomic incs, reaches PK k + u + 1 for occupant k), the first packet only once the
//      next chip's destination slot s' has freed its previous occupant (credit word d K + s' >= k'): a fused write +
//      atomic inc of the destination's arrival word, through the mux of direction d. One packet a call.
//   release_slots: a slot frees once compute is done with its occupant and every forward has been sent; the next
//      occupant's sender is told: the BRISC through FREEW word s (an own expert, read from DRAM), or the core of the
//      chip it comes from through a fabric inline write of k + 1 into that core's credit word (through the mux of the
//      other direction).
//   send_x_row (column 1): this core's tilized x rows (the odd rows; the BRISC of column 0 sends the even ones) from
//      its own x ring slot to the partner's, then flags the slot here too.
//   push_x_rows: x row q to compute (CB 0, KSL tiles) once its sender's flag landed; credits (XCRED) the rows compute
//      consumed here and at the partner.
//   push_landed_rows / send_partials_up: the K split's reduce-scatter. Landing row q to compute (CB 4) once all HALF
//      contributors' partials landed (LCRED credits the consumed rows here and to the rows above); this core's
//      partials of row q to the owners above it (the BRISC sends the others down).
//   forward_h_up / start_h_chain / push_h_rows: the h ring. Column 1's leader of row q (q % HALF == Y) starts the
//      row's part chain (flagged here, sent to the partner); every core passes each part one row up (the BRISC: one row
//      down); row q goes to compute (CB 2) once both column parts landed and both forwarders passed it; the consumed
//      rows are credited (WL_HCRED) to the column and the partner.
//   write_outputs: each down row tile (CB 17) row by row to the token's result row (row-major output, posted writes).
// Every wait of the weight queues and the BRISC's own reads is on an event earlier in the schedule's model time, and
// the fabric never blocks for long (every packet's landing slot is free before it is sent), so the lanes cannot
// deadlock.
//
// Slot tables (L1, loaded by the BRISC): word 0 order length, 1..K occupants a slot, K+1..2K slot table offsets, the
// order from word 16 (e | s << 16); occupant k of slot s: 4 words at offset_s + 4 k: e | kind << 16 | fwd << 18 |
// next kind << 20 (kind: 1 own, 2 from direction 0, 3 from direction 1; fwd: bit d set if it goes on in direction d),
// then the destination of direction 0 and 1 (s' | k' << 3: slot and occupant index on the next chip), own index.
// L1 state words are 16 B apart.
//
// RT: 0 J, 1 g, 2 order length, 3 column 0 NoC x, 4 column 1 NoC x, 5 row 0 NoC y, 6 stamps, 7 out addr, 8 mesh id,
//     9 next chip direction 0, 10 next chip direction 1, 11 this core's NoC xy (x | y << 8), 12 x addr, 13 idx addr,
//     14 counts addr, 15 table addr, 16 own slices addr, 17 destination lists addr, then 18 + 17 d: the mux client RT
//     args of direction d (none with WL_NO_FABRIC)
// CT: 0 KT, 1 BK, 2 KTD, 3 DCOLS, 4 GC, 5 G, 6 NS (h ring rows), 7 NX (x ring rows), 8 h flags, 9 x ring, 10 x flags,
//     11 xprog, 12-15 group rect (NOC1), 16 x tile bytes, 17 counts L1, 18 table L1, 19 h ring, 20 h tile bytes,
//     21 arrival words (K), 22 unused, 23 HT, 24 gate/up slots, 25 down slots, 26 credit words (2 K), 27 FREEW (K),
//     28 CHT (tiles a packet), 29 W tile bytes, 30-34 mux client CT args (buffers, buffer bytes, status, termination
//     signal, clients; placeholders with WL_NO_FABRIC), then TensorAccessorArgs(out), (x), (idx), (counts), (table),
//     (own slices), (destination lists), then RMAX, x row bytes, NEXP, table page bytes, idx scratch L1, D (the BRISC's
//     chunk reads in flight)
// Defines: WL_K (slots), WL_KS (KSL), WL_KS_* (the K split's L1 words and rings), WL_HP (h pieces), WL_HCRED,
// WL_Y_FENCE (the output's first spare row), WL_WPOLL (the weight queues every WL_WPOLL turns), WL_NO_FABRIC (one
// chip, every expert its own: no mux connections, nothing forwarded, no credits sent), WL_HO_BUFSZ (one-way lanes:
// direction 1 is a header-only channel).
//
// Outputs: the compute pack-untilizes each down row tile (32 rows x DCOLS * 32 columns, row after row in CB 17); each
// row goes to its own row of the row-major output, at this core's columns: the row's entry in the expert's destination
// list (expert e's page, entry p for its p-th token). Rows past the expert's count are not written. The writes are
// posted (no acks: DRAM reads and acknowledged DRAM writes on one NoC can hang the chip) and fenced at the end.
#include "api/dataflow/dataflow_api.h"
#ifndef WL_NO_FABRIC
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_interface.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/mesh/api.h"
using namespace tt::tt_fabric::mesh::experimental;
#endif

// h ring slot credits (see stream_writer.cpp): may row q be written into the ring slot of the core whose consumed
// count is at WL_HCRED word `word` (it has consumed row q - NS)?
#define H_SLOT_FREE(word, q) \
    ((q) < NS || *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(WL_HCRED + (word) * 16) >= (q) - NS + 1)
constexpr uint32_t x_cb = tt::CBIndex::c_0;
constexpr uint32_t gu_cb = tt::CBIndex::c_1;
constexpr uint32_t h_cb = tt::CBIndex::c_2;
constexpr uint32_t dn_cb = tt::CBIndex::c_3;
constexpr uint32_t x_tilized_cb = tt::CBIndex::c_8;
// semaphores: the h tiles arrived at this core as a row leader (counted by the BRISCs), the leader's h flag source
constexpr uint32_t SEM_H_ARRIVED = 1, SEM_H_FLAG_SRC = 5;
#ifndef WL_WPOLL
#define WL_WPOLL 1
#endif
#ifndef WL_K
#define WL_K 3
#endif
constexpr uint32_t H_LEADER_COLS = 2;  // columns whose h leaders start their chains from this RISC (bit c)
constexpr uint32_t K = WL_K;           // weight slots a core
static_assert(K >= 1 && K <= 7);       // (3-bit slot fields in the tables)

// An h row part (T tiles of tb bytes) moves in P pieces, split on tile boundaries, piece p followed by its own flag at
// word p of the slot's 16 B (same command buffer, NoC and VC: after its piece), sent from word p of the 16 B flag
// source (a NoC write keeps the address's offset within 16 B: an origin's scratch holds its value in all four words).
// A forwarder passes piece p on as soon as its flag has landed, from its own flag word p (value q + 1, stable until
// the slot's credit); a slot is complete once word P - 1 has landed.
#ifndef WL_HP
#define WL_HP 1
#endif
constexpr uint32_t HP = WL_HP, H_LAST_FLAG = (HP - 1) * 4;
template <uint32_t T, uint32_t P>
FORCE_INLINE void piece_data(uint32_t p, uint32_t src, uint32_t x, uint32_t y, uint32_t dst, uint32_t tb) {
    const uint32_t o = (p * T / P) * tb, n = ((p + 1) * T / P) * tb - o;
    noc_async_write(src + o, get_noc_addr(x, y, dst + o), n);
}
FORCE_INLINE void piece_flag(uint32_t p, uint32_t x, uint32_t y, uint32_t flag_src, uint32_t flag_dst) {
    noc_async_write(flag_src + 4 * p, get_noc_addr(x, y, flag_dst + 4 * p), 4);
}
template <uint32_t T, uint32_t P>
FORCE_INLINE void piece_hop(
    uint32_t p, uint32_t src, uint32_t x, uint32_t y, uint32_t dst, uint32_t tb, uint32_t flag_src, uint32_t flag_dst) {
    piece_data<T, P>(p, src, x, y, dst, tb);
    piece_flag(p, x, y, flag_src, flag_dst);
}

// h chain in a column of HALF rows: does row y pass a part whose leader is row r one row up (this RISC, NOC1)? (The
// BRISC passes it one row down.)
template <uint32_t HALF>
FORCE_INLINE bool passes_up(uint32_t y, uint32_t r) {
    return r >= y && y > 0;
}

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KTD = get_compile_time_arg_val(2);
    constexpr uint32_t DCOLS = get_compile_time_arg_val(3);
    constexpr uint32_t GC = get_compile_time_arg_val(4);
    constexpr uint32_t NS = get_compile_time_arg_val(6);
    constexpr uint32_t NX = get_compile_time_arg_val(7);
    constexpr uint32_t hflags = get_compile_time_arg_val(8);
    constexpr uint32_t xring = get_compile_time_arg_val(9);
    constexpr uint32_t xflags = get_compile_time_arg_val(10);
    constexpr uint32_t xtile = get_compile_time_arg_val(16);
    constexpr uint32_t counts_l1 = get_compile_time_arg_val(17);
    constexpr uint32_t table_l1 = get_compile_time_arg_val(18);
    constexpr uint32_t hring = get_compile_time_arg_val(19), htile = get_compile_time_arg_val(20);
    constexpr uint32_t arrival_addr = get_compile_time_arg_val(21);
    constexpr uint32_t HT = get_compile_time_arg_val(23);
    constexpr uint32_t gu_slots = get_compile_time_arg_val(24), dn_slots = get_compile_time_arg_val(25);
    constexpr uint32_t credit_addr = get_compile_time_arg_val(26), freew_addr = get_compile_time_arg_val(27);
    constexpr uint32_t CHT = get_compile_time_arg_val(28), wtile = get_compile_time_arg_val(29);
    constexpr uint8_t mux_nbuf = get_compile_time_arg_val(30);
    constexpr size_t mux_bufsz = get_compile_time_arg_val(31);
    constexpr size_t mux_status = get_compile_time_arg_val(32);
    constexpr size_t mux_term = get_compile_time_arg_val(33);
    constexpr uint32_t mux_clients = get_compile_time_arg_val(34);
    constexpr auto out_args = TensorAccessorArgs<35>();
    constexpr auto x_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
    constexpr auto own_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr auto dest_args = TensorAccessorArgs<own_args.next_compile_time_args_offset()>();
    constexpr uint32_t RB = dest_args.next_compile_time_args_offset();
    constexpr uint32_t RMAX = get_compile_time_arg_val(RB);
    constexpr uint32_t idx_l1 = get_compile_time_arg_val(RB + 4);
    constexpr uint32_t D = get_compile_time_arg_val(RB + 5);
    constexpr uint32_t HALF = GC / 2;
    constexpr uint32_t WGU = KT * 2, WDN = KTD * DCOLS;
    constexpr uint32_t GU_PK = WGU / CHT, PK = (WGU + WDN) / CHT;  // packets of a slice (gate / up first)
    static_assert(WGU % CHT == 0 && WDN % CHT == 0);

    // (g is unused; its read is kept: dropping it changes the code)
    [[maybe_unused]] const uint32_t J = get_arg_val<uint32_t>(0), g = get_arg_val<uint32_t>(1),
                                    order_len = get_arg_val<uint32_t>(2);
    const uint32_t col_x[2] = {get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4)};
    const uint32_t row0_y = get_arg_val<uint32_t>(5);
    [[maybe_unused]] const uint16_t my_mesh = get_arg_val<uint32_t>(8);
    [[maybe_unused]] const uint8_t next_chip[2] = {
        (uint8_t)get_arg_val<uint32_t>(9), (uint8_t)get_arg_val<uint32_t>(10)};
    const uint32_t my_xy = get_arg_val<uint32_t>(11);
    [[maybe_unused]] const uint32_t my_x = my_xy & 0xFF, my_y = my_xy >> 8;

    // the BRISC has loaded the counts and the slot tables once counts word 0 is set
    volatile tt_l1_ptr uint32_t* counts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts_l1);
    do {
        invalidate_l1_cache();
    } while (counts[0] == 0);
    volatile tt_l1_ptr uint32_t* tab = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table_l1);
    volatile tt_l1_ptr uint32_t* order = tab + 16;
    auto row_tiles_of = [&](uint32_t n) { return (counts[16 + (order[n] & 0xFFFF)] + 31) / 32; };
    uint32_t total_rows = 0, total_x = 0;  // row tiles of all order entries; x ring rows
    for (uint32_t n = 0; n < order_len; ++n) {
        total_rows += row_tiles_of(n);
    }
    total_x = total_rows;  // (K split: the x ring holds whole rows)
    constexpr uint32_t KSL = WL_KS, KS_NW = 2 * HALF, KS_LT = 2 * HALF;
    auto l1_word = [](uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); };

#ifndef WL_NO_FABRIC
    // ---- mux connections (index d: to the next chip in direction d), packet headers
    tt::tt_fabric::WorkerToFabricMuxSender<mux_nbuf> mux[2];
    bool master[2];
    uint32_t term_sync[2], term_x[2], term_y[2];
    uint8_t mux_x[2], mux_y[2];
    for (uint32_t d = 0; d < 2; ++d) {
        size_t a_ = 18 + 17 * d;
        a_++;  // connection valid
        master[d] = get_arg_val<uint32_t>(a_++) != 0;
        mux_x[d] = get_arg_val<uint32_t>(a_++);
        mux_y[d] = get_arg_val<uint32_t>(a_++);
        const size_t ch_base = get_arg_val<uint32_t>(a_++), conn_info = get_arg_val<uint32_t>(a_++);
        const size_t handshake = get_arg_val<uint32_t>(a_++), flow = get_arg_val<uint32_t>(a_++);
        const size_t bufidx = get_arg_val<uint32_t>(a_++);
        const uint8_t chan = get_arg_val<uint32_t>(a_++);
        term_sync[d] = get_semaphore(get_arg_val<uint32_t>(a_++));
        const uint32_t l_status = get_semaphore(get_arg_val<uint32_t>(a_++));
        const uint32_t l_flow = get_semaphore(get_arg_val<uint32_t>(a_++));
        const uint32_t l_teardown = get_semaphore(get_arg_val<uint32_t>(a_++));
        const uint32_t l_bufidx = get_semaphore(get_arg_val<uint32_t>(a_++));
        term_x[d] = get_arg_val<uint32_t>(a_++);
        term_y[d] = get_arg_val<uint32_t>(a_++);
#ifdef WL_HO_BUFSZ
        // (one-way lanes: direction 1 is a header-only channel of the partner lane's mux, for the credits)
        const size_t bufsz = d == 1 ? WL_HO_BUFSZ : mux_bufsz;
#else
        const size_t bufsz = mux_bufsz;
#endif
        mux[d] = tt::tt_fabric::build_connection_to_fabric_endpoint<mux_nbuf>(
            mux_x[d],
            mux_y[d],
            chan,
            mux_nbuf,
            bufsz,
            ch_base,
            conn_info,
            handshake,
            flow,
            bufidx,
            l_flow,
            l_teardown,
            l_bufidx);
        tt::tt_fabric::wait_for_fabric_endpoint_ready(mux_x[d], mux_y[d], mux_status, l_status);
        tt::tt_fabric::fabric_client_connect(mux[d]);
    }
    PacketHeaderPool::reset();
    volatile tt_l1_ptr PACKET_HEADER_TYPE* packet_hdr[2] = {
        PacketHeaderPool::allocate_header(), PacketHeaderPool::allocate_header()};
    volatile tt_l1_ptr PACKET_HEADER_TYPE* credit_hdr = PacketHeaderPool::allocate_header();
#endif

    // ---- slots: current occupant (its table entry cached in registers), its packets sent a direction, computed
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);
    [[maybe_unused]] volatile tt_l1_ptr uint32_t* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(credit_addr);
    volatile tt_l1_ptr uint32_t* freew = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(freew_addr);
    uint32_t occupant[K] = {}, packets_sent[K][2] = {}, occ_expert[K], occ_fwd[K], occ_next_kind[K], occ_dest[K][2],
             occ_base[K];
    bool live[K], computed[K] = {};
    auto load_occupant = [&](uint32_t s) {
        live[s] = occupant[s] < tab[1 + s];
        occ_base[s] = PK * occupant[s];
        if (live[s]) {
            volatile tt_l1_ptr uint32_t* entry = tab + tab[1 + K + s] + 4 * occupant[s];
            const uint32_t word0 = entry[0];
            occ_expert[s] = word0 & 0xFFFF;
            occ_fwd[s] = (word0 >> 18) & 3;
            occ_next_kind[s] = (word0 >> 20) & 3;
            occ_dest[s][0] = entry[1];
            occ_dest[s][1] = entry[2];
        } else {
            occ_expert[s] = 0xFFFF;
            occ_fwd[s] = occ_next_kind[s] = 0;
        }
    };
    for (uint32_t s = 0; s < K; ++s) {
        load_occupant(s);
    }
    // packet u of slot s in this core's L1 (same on every chip)
    [[maybe_unused]] auto packet_addr = [&](uint32_t s, uint32_t u) {
        return u < GU_PK ? gu_slots + (s * WGU + u * CHT) * wtile : dn_slots + (s * WDN + (u - GU_PK) * CHT) * wtile;
    };

    // ---- push_weights: weights to compute in the chip's order; track what compute popped
    uint32_t gu_pushed = 0, dn_pushed = 0, entries_computed = 0, gu_popped = 0, dn_popped = 0;
    const uintptr_t gu_acked = (uintptr_t)get_cb_tiles_acked_ptr(gu_cb),
                    dn_acked = (uintptr_t)get_cb_tiles_acked_ptr(dn_cb);
    uint16_t gu_acked_last = (uint16_t)reg_read(gu_acked), dn_acked_last = (uint16_t)reg_read(dn_acked);
    auto push_weights = [&]() -> bool {
        bool did = false;
        if (gu_pushed < order_len) {
            const uint32_t o = order[gu_pushed], s = o >> 16;
            if (occ_expert[s] == (o & 0xFFFF) && arrived[s * 4] >= occ_base[s] + GU_PK &&
                cb_pages_reservable_at_back(gu_cb, WGU)) {
                cb_reserve_back(gu_cb, WGU);
                cb_push_back(gu_cb, WGU);
                ++gu_pushed;
                did = true;
            }
        }
        if (dn_pushed < gu_pushed) {
            const uint32_t o = order[dn_pushed], s = o >> 16;
            if (occ_expert[s] == (o & 0xFFFF) && arrived[s * 4] >= occ_base[s] + PK &&
                cb_pages_reservable_at_back(dn_cb, WDN)) {
                cb_reserve_back(dn_cb, WDN);
                cb_push_back(dn_cb, WDN);
                ++dn_pushed;
                did = true;
            }
        }
        const uint16_t a = (uint16_t)reg_read(gu_acked), b = (uint16_t)reg_read(dn_acked);
        gu_popped += (uint16_t)(a - gu_acked_last);
        dn_popped += (uint16_t)(b - dn_acked_last);
        gu_acked_last = a;
        dn_acked_last = b;
        uint32_t f = gu_popped / WGU;
        if (dn_popped / WDN < f) {
            f = dn_popped / WDN;
        }
        while (entries_computed < f) {  // order entry `entries_computed` is computed: its slot's current occupant
            computed[order[entries_computed] >> 16] = true;
            ++entries_computed;
            did = true;
        }
        return did;
    };

    // ---- forward_packet: forward the slots' occupants, a packet a call; release_slots: release finished slots
    [[maybe_unused]] uint32_t fwd_cursor = 0, n_fwd = 0, n_credit = 0;
#ifdef WL_NO_FABRIC
    auto forward_packet = [&]() -> bool { return false; };  // (one chip: no slot occupant goes on to another chip)
#else
    auto forward_packet = [&]() -> bool {
        for (uint32_t t = 0; t < 2 * K; ++t) {  // (round robin over (slot, direction))
            const uint32_t s = (fwd_cursor + t) % K, d = ((fwd_cursor + t) / K) % 2;
            if (!((occ_fwd[s] >> d) & 1) || packets_sent[s][d] >= PK) {
                continue;
            }
            const uint32_t u = packets_sent[s][d];
            if (arrived[s * 4] < occ_base[s] + u + 1) {
                continue;
            }
            const uint32_t dst_slot = occ_dest[s][d] & 7, dst_occupant = occ_dest[s][d] >> 3;
            if (u == 0 && credit[(d * K + dst_slot) * 4] < dst_occupant) {
                continue;
            }
            if (!mux[d].edm_has_space_for_packet()) {  // (never block this RISC: its x / h queues feed the group)
                continue;
            }
            // (the previous send's header and payload must have left L1 before the header is reused: flushed here
            // rather than right after each send, so the payload drains while this RISC serves its other queues)
            noc_async_writes_flushed();
            fabric_unicast_noc_fused_unicast_with_atomic_inc(
                &mux[d],
                packet_hdr[d],
                next_chip[d],
                my_mesh,
                packet_addr(s, u),
                CHT * wtile,
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    get_noc_addr(my_x, my_y, packet_addr(dst_slot, u)),
                    get_noc_addr(my_x, my_y, arrival_addr + dst_slot * 16),
                    1,
                    false});
            ++packets_sent[s][d];
            ++n_fwd;
            fwd_cursor = fwd_cursor + t + 1;
            return true;
        }
        return false;
    };
#endif
    auto release_slots = [&]() -> bool {
        bool did = false;
        for (uint32_t s = 0; s < K; ++s) {
            if (!live[s] || !computed[s]) {
                continue;
            }
            const uint32_t fwd = occ_fwd[s];
            if (((fwd & 1) && packets_sent[s][0] < PK) || ((fwd & 2) && packets_sent[s][1] < PK)) {
                continue;
            }
            const uint32_t next_kind = occ_next_kind[s], next = occupant[s] + 1;
#ifndef WL_NO_FABRIC
            if (next_kind >= 2 && !mux[1 - (next_kind - 2)].edm_has_space_for_packet()) {
                continue;
            }
#endif
            noc_async_writes_flushed();  // (every forward of the slot has left L1 before it is refilled)
            if (next_kind == 1) {
                freew[s * 4] = next;  // (the BRISC reads the chip's own next expert into it)
            }
#ifndef WL_NO_FABRIC
            else if (next_kind >= 2) {
                // next occupant arrives on direction d = next_kind - 2 from the previous chip in d: through mux 1 - d
                const uint32_t d = next_kind - 2;
                fabric_unicast_noc_unicast_inline_write(
                    &mux[1 - d],
                    credit_hdr,
                    next_chip[1 - d],
                    my_mesh,
                    tt::tt_fabric::NocUnicastInlineWriteCommandHeader{
                        get_noc_addr(my_x, my_y, credit_addr + (d * K + s) * 16), next});
                ++n_credit;
            }
#endif
            occupant[s] = next;
            packets_sent[s][0] = packets_sent[s][1] = 0;
            computed[s] = false;
            load_occupant(s);
            did = true;
        }
        return did;
    };
    auto slots_done = [&]() {
        for (uint32_t s = 0; s < K; ++s) {
            if (live[s]) {
                return false;
            }
        }
        return true;
    };

    auto wall = []() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    [[maybe_unused]] uint32_t last_t = wall();  // (unused; its clock read is kept: removing it changes the code)
    // ---- send_x_row (column 1): this core's tilized x rows q (q % 2 == 1) -> its partner's ring slot (NOC1 west), as
    // the BRISC's QX does for column 0
    const bool x_sender = J / HALF == 1;
    uint32_t xs_row = 1;
    auto send_x_row = [&]() -> bool {
        // (compute tilized row xs_row straight into its ring slot here and signalled it with one CB 8 page: send it to
        // the partner, then flag it here - after the send has left, so compute cannot reuse the slot under it)
        if (!x_sender || xs_row >= total_rows || !cb_pages_available_at_front(x_tilized_cb, 1)) {
            return false;
        }
        if (xs_row >= NX) {
            invalidate_l1_cache();
            if (*l1_word(WL_KS_XCRED + 16) < xs_row - NX + 1) {  // (the partner consumed row xs_row - NX)
                return false;
            }
        }
        const uint32_t C = J / HALF, Y = J % HALF;
        const uint32_t a = xring + (xs_row % NX) * KSL * xtile, fl = xflags + ((xs_row % NX) * 2 + C) * 16;
        *l1_word(WL_KS_SCR + 2 * 16) = xs_row + 1;  // (this RISC's x flag source)
        noc_async_write(a, get_noc_addr(col_x[1 - C], row0_y + Y, a), KSL * xtile);
        noc_async_write(WL_KS_SCR + 2 * 16, get_noc_addr(col_x[1 - C], row0_y + Y, fl), 4);
        noc_async_writes_flushed();
        *l1_word(fl) = xs_row + 1;
        cb_pop_front(x_tilized_cb, 1);
        xs_row += 2;
        return true;
    };
    // (a former token gather's progress: always done, but kept in the exit test - dropping it changes the code)
    uint32_t gather_n = order_len, gather_state = 0;

    // ---- forward_h_up: h chain, one row up (NOC1): row parts i = 2 q + c in order, those whose leader row q % HALF is
    // >= this row. The BRISC's down-chain progress is in semaphore 0's high half; publish_h_up publishes this one's
    // without a blocking flush, once this RISC's writes have all left.
    volatile tt_l1_ptr uint32_t* brisc_fwd_word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    // (x_walked / x_published: an x forwarder's progress, which no longer exists - always total_x, but kept, in the
    // publish and the exit test: dropping them changes the generated code)
    const uint32_t x_walked = total_x;
    const uint32_t total_hd = 2 * total_rows, YH = J % HALF, CH = J / HALF;  // (YH, CH: this core's Y and C)
    uint32_t hu_part = YH > 0 ? 0 : total_hd, hu_piece = 0;
    bool hu_data_sent = false;
    uint32_t x_published = x_walked, hu_published = hu_part;
    auto publish_h_up = [&]() -> bool {
        if ((x_published != x_walked || hu_published != hu_part) && ncrisc_noc_nonposted_writes_sent(noc_index)) {
            x_published = x_walked;
            hu_published = hu_part;
            return true;
        }
        return false;
    };
    auto forward_h_up = [&]() -> bool {
        bool did = publish_h_up();
        if (hu_part >= total_hd) {
            return did;
        }
        const uint32_t q = hu_part / 2, c = hu_part % 2;
        if (passes_up<HALF>(YH, q % HALF)) {
            const uint32_t f = hflags + ((q % NS) * 2 + c) * 16;
            const uint32_t part = hring + ((q % NS) * KTD + c * HALF) * htile;
            do {
                if (!hu_data_sent) {
                    invalidate_l1_cache();
                    if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(f + 4 * hu_piece) < q + 1 ||
                        !H_SLOT_FREE(YH - 1, q)) {
                        return did;
                    }
                    piece_data<HALF, HP>(hu_piece, part, col_x[CH], row0_y + YH - 1, part, htile);
                    hu_data_sent = did = true;
                }
                piece_flag(hu_piece, col_x[CH], row0_y + YH - 1, f, f);
                hu_data_sent = false;
            } while (++hu_piece < HP);
            hu_piece = 0;
        }
        ++hu_part;
        return true;
    };
    auto h_forwarders_passed = [&](uint32_t q) {
        return hu_published >= 2 * q + 2 && (*brisc_fwd_word >> 16) >= 2 * q + 2;
    };
    // ---- push_x_rows: x row q to compute (CB 0, KSL tiles) once its sender's flag (word q % 2 of the slot's 2) reads
    // >= q + 1; rows popped by compute -> XCRED word 0 here and word 1 at the partner
    uint32_t x_pushed = 0, x_popped_pages = 0, x_credited = 0;
    const uintptr_t x_acked = (uintptr_t)get_cb_tiles_acked_ptr(x_cb);
    uint16_t x_acked_last = (uint16_t)reg_read(x_acked);
    auto push_x_rows = [&]() -> bool {
        bool did = false;
        if (x_pushed < total_x && cb_pages_reservable_at_back(x_cb, KSL)) {
            invalidate_l1_cache();
            if (*l1_word(xflags + ((x_pushed % NX) * 2 + x_pushed % 2) * 16) >= x_pushed + 1) {
                cb_reserve_back(x_cb, KSL);
                cb_push_back(x_cb, KSL);
                ++x_pushed;
                did = true;
            }
        }
        const uint16_t a = (uint16_t)reg_read(x_acked);
        x_popped_pages += (uint16_t)(a - x_acked_last);
        x_acked_last = a;
        if (x_popped_pages / KSL > x_credited) {
            x_credited = x_popped_pages / KSL;
            *l1_word(WL_KS_XCRED) = x_credited;
            noc_inline_dw_write(get_noc_addr(col_x[1 - J / HALF], row0_y + J % HALF, WL_KS_XCRED + 16), x_credited);
            did = true;
        }
        return did;
    };
    // ---- push_landed_rows: landing row q (CB 4, KS_LT tiles) to compute once all HALF contributors' flags of landing
    // slot q % WL_KS_D read >= q + 1; rows popped by compute -> LCRED word Y here (the BRISC credits the rows below)
    // and at the rows above
    uint32_t land_pushed = 0, land_popped_pages = 0, land_consumed = 0;
    const uintptr_t land_acked = (uintptr_t)get_cb_tiles_acked_ptr(tt::CBIndex::c_4);
    uint16_t land_acked_last = (uint16_t)reg_read(land_acked);
    auto push_landed_rows = [&]() -> bool {
        bool did = false;
        if (land_pushed < total_rows && cb_pages_reservable_at_back(tt::CBIndex::c_4, KS_LT)) {
            invalidate_l1_cache();
            bool all = true;
            for (uint32_t k = 0; k < HALF && all; ++k) {
                all = *l1_word(WL_KS_LFLAGS + ((land_pushed % WL_KS_D) * HALF + k) * 16) >= land_pushed + 1;
            }
            if (all) {
                cb_reserve_back(tt::CBIndex::c_4, KS_LT);
                cb_push_back(tt::CBIndex::c_4, KS_LT);
                ++land_pushed;
                did = true;
            }
        }
        const uint16_t a = (uint16_t)reg_read(land_acked);
        land_popped_pages += (uint16_t)(a - land_acked_last);
        land_acked_last = a;
        if (land_popped_pages / KS_LT > land_consumed) {
            land_consumed = land_popped_pages / KS_LT;
            *l1_word(WL_KS_LCRED + (J % HALF) * 16) = land_consumed;
            for (uint32_t o = 0; o < J % HALF; ++o) {
                noc_inline_dw_write(
                    get_noc_addr(col_x[J / HALF], row0_y + o, WL_KS_LCRED + (J % HALF) * 16), land_consumed);
            }
            did = true;
        }
        return did;
    };
    // ---- send_partials_up: row q's partials (2 tiles an owner) to the owners above (NOC1, wrapping round the column)
    // once the BRISC published PAVAIL (scratch word 4) >= q + 1 (row q at slot q % WL_KS_PD of the partial ring), each
    // once its owner consumed row q - WL_KS_D (LCRED); then PDONE (scratch word 5) = q + 1 lets the BRISC pop the row
    uint32_t pu_row = 0, pu_owners_sent = 0;
    auto send_partials_up = [&]() -> bool {
        if (pu_row >= total_rows) {
            return false;
        }
        invalidate_l1_cache();
        if (*l1_word(WL_KS_SCR + 4 * 16) < pu_row + 1) {
            return false;
        }
        const uint32_t C = J / HALF, Y = J % HALF;
        if (pu_owners_sent == 0) {
            *l1_word(WL_KS_SCR + 3 * 16) = pu_row + 1;  // (this RISC's partial flag source)
        }
        const uint32_t src = WL_KS_PRING + (pu_row % WL_KS_PD) * KS_NW * WL_KS_PTILE, sl = pu_row % WL_KS_D;
        bool did = false;
        constexpr uint32_t PU_N = HALF - WL_KS_BAL;  // (the rows 1 .. PU_N up; the BRISC sends WL_KS_BAL down)
        while (pu_owners_sent < PU_N) {
            const uint32_t o = (Y + HALF - 1 - pu_owners_sent) % HALF;
            if (pu_row >= WL_KS_D && *l1_word(WL_KS_LCRED + o * 16) < pu_row - WL_KS_D + 1) {
                return did;
            }
            const uint32_t oy = row0_y + o;
            noc_async_write(
                src + 2 * o * WL_KS_PTILE,
                get_noc_addr(col_x[C], oy, WL_KS_LAND + (sl * KS_LT + 2 * Y) * WL_KS_PTILE),
                2 * WL_KS_PTILE);
            noc_async_write(WL_KS_SCR + 3 * 16, get_noc_addr(col_x[C], oy, WL_KS_LFLAGS + (sl * HALF + Y) * 16), 4);
            ++pu_owners_sent;
            did = true;
        }
        noc_async_writes_flushed();
        *l1_word(WL_KS_SCR + 5 * 16) = pu_row + 1;  // PDONE
        ++pu_row;
        pu_owners_sent = 0;
        return true;
    };
    auto ks_done = [&]() { return land_pushed >= total_rows && land_consumed >= total_rows && pu_row >= total_rows; };
    // ---- push_h_rows: h ring rows to compute (CB 2, KTD tiles); this core's consumed count to its column and its
    // partner (WL_HCRED word Y at each core of the column, word HALF at the partner)
    uint32_t h_pushed = 0;
    uint32_t h_popped_pages = 0, h_consumed = 0;
    const uintptr_t h_acked = (uintptr_t)get_cb_tiles_acked_ptr(h_cb);
    uint16_t h_acked_last = (uint16_t)reg_read(h_acked);
    auto push_h_rows = [&]() -> bool {
        {
            const uint16_t a = (uint16_t)reg_read(h_acked);
            h_popped_pages += (uint16_t)(a - h_acked_last);
            h_acked_last = a;
            if (h_popped_pages / KTD > h_consumed) {
                h_consumed = h_popped_pages / KTD;
                const uint32_t C = J / HALF, Y = J % HALF;
                for (uint32_t o = 0; o < HALF; ++o) {
                    if (o == Y) {
                        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(WL_HCRED + Y * 16) = h_consumed;
                    } else {
                        noc_inline_dw_write(get_noc_addr(col_x[C], row0_y + o, WL_HCRED + Y * 16), h_consumed);
                    }
                }
                noc_inline_dw_write(get_noc_addr(col_x[1 - C], row0_y + Y, WL_HCRED + HALF * 16), h_consumed);
                return true;
            }
        }
        if (h_pushed >= total_rows || !cb_pages_reservable_at_back(h_cb, KTD)) {
            return false;
        }
        invalidate_l1_cache();
        for (uint32_t c = 0; c < 2; ++c) {
            if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hflags + ((h_pushed % NS) * 2 + c) * 16 + H_LAST_FLAG) <
                h_pushed + 1) {
                return false;
            }
        }
        if (!h_forwarders_passed(h_pushed)) {  // (the row's slot is read for hops until both forwarders passed it)
            return false;
        }
        cb_reserve_back(h_cb, KTD);
        cb_push_back(h_cb, KTD);
        ++h_pushed;
        return true;
    };
    uint32_t t_max[4] = {0, 0, 0, 0}, t_total[4] = {0, 0, 0, 0};
    // ---- start_h_chain: column 1's h leader rows (rows q with q % HALF == Y; see the BRISC's Q3 for column 0)
    const uint32_t C = J / HALF, Y = J % HALF;
    const uint32_t h_arrived = get_semaphore(SEM_H_ARRIVED);
    const uint32_t h_flag_src_addr = get_semaphore(SEM_H_FLAG_SRC);
    volatile tt_l1_ptr uint32_t* h_flag_src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h_flag_src_addr);
    const bool h_leader = (H_LEADER_COLS >> C) & 1;
    uint32_t led_rows = 0, lead_row = Y;
    auto start_h_chain = [&]() -> bool {
        if (!((H_LEADER_COLS >> C) & 1) || lead_row >= total_rows) {
            return false;
        }
        invalidate_l1_cache();
        if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h_arrived) < HALF * (led_rows + 1)) {
            return false;  // (the row's HALF h tiles of this column have not all arrived)
        }
        const uint32_t part = hring + ((lead_row % NS) * KTD + C * HALF) * htile;
        for (uint32_t p = 0; p < 4; ++p) {  // (all four words: see piece_hop)
            h_flag_src[p] = lead_row + 1;
        }
        // (chain start: the part is in place here; flag it locally, send it to the partner column, and the forwarders
        // take it on from both)
        if (!H_SLOT_FREE(HALF, lead_row)) {  // (the partner has consumed row lead_row - NS)
            return false;
        }
        const uint32_t hf = hflags + ((lead_row % NS) * 2 + C) * 16;
        for (uint32_t p = 0; p < HP; ++p) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hf)[p] = lead_row + 1;
        }
        for (uint32_t p = 0; p < HP; ++p) {
            piece_hop<HALF, HP>(p, part, col_x[1 - C], row0_y + Y, part, htile, h_flag_src_addr, hf);
        }
        noc_async_writes_flushed();
        ++led_rows;
        lead_row += HALF;
        return true;
    };
    // ---- write_outputs: down row tiles (CB 17) to DRAM, on NOC1 (the BRISC's NOC0 keeps the DRAM reads), each row to
    // its destination row. A state machine (0: next row tile, 1: its 32 destinations requested, 2: its rows written):
    // the destinations are read on their own transaction id, and the pages are freed once the writes have left.
    constexpr uint32_t y_cb = tt::CBIndex::c_17;
    uint32_t y_written = 0, y_entry = 0, y_row_tile = 0;
    constexpr uint32_t Y_TRID = 0xD;  // (the BRISC's own chunk reads use 1..D)
    static_assert(D < Y_TRID);
    constexpr uint32_t seg = DCOLS * 64;  // a row's bytes at this core's columns
    const auto out_rows = TensorAccessor(out_args, get_arg_val<uint32_t>(7), HT * 64);
    const auto dest_lists = TensorAccessor(dest_args, get_arg_val<uint32_t>(17), RMAX * 32 * 4);
    constexpr uint32_t dest_l1 = idx_l1 + 8 * 128;  // (past the BRISC's 8 rows of gathered token ids)
    volatile tt_l1_ptr uint32_t* dest = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dest_l1);
    uint32_t y_state = 0;
    auto write_outputs = [&]() -> bool {
        if (y_state == 2) {
            if (!ncrisc_noc_posted_writes_sent(noc_index)) {
                return false;
            }
            cb_pop_front(y_cb, DCOLS);
            ++y_row_tile;
            ++y_written;
            y_state = 0;
            return true;
        }
        if (y_state == 1) {
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, Y_TRID) ||
                !cb_pages_available_at_front(y_cb, DCOLS)) {
                return false;
            }
            invalidate_l1_cache();
            const uint32_t m = counts[16 + (order[y_entry] & 0xFFFF)] - y_row_tile * 32;
            uint32_t l1 = get_read_ptr(y_cb);
            for (uint32_t r = 0; r < (m < 32 ? m : 32); ++r, l1 += seg) {
                noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(l1, out_rows.get_noc_addr(dest[r], J * seg), seg);
            }
            y_state = 2;
            return true;
        }
        if (y_written >= total_rows) {
            return false;
        }
        while (y_row_tile >= row_tiles_of(y_entry)) {
            ++y_entry;
            y_row_tile = 0;
        }
        noc_async_read_set_trid(Y_TRID);
        noc_async_read(dest_lists.get_noc_addr(order[y_entry] & 0xFFFF) + y_row_tile * 128, dest_l1, 128);
        noc_async_read_set_trid(0);
        y_state = 1;
        return true;
    };
    uint32_t t_busy[4] = {0, 0, 0, 0};
    const uint32_t t_start = wall();
    uint32_t iter = 0, t_fwd = 0;  // (t_fwd: loop time in the up-forwarder, part of t_total[2])
    while (true) {
        bool fwd_busy = forward_h_up();
        const uint32_t t0 = wall();
        const bool y_busy = write_outputs();
        const bool lead_busy = start_h_chain();
        bool w_busy = false;
        if (++iter % WL_WPOLL == 0) {  // (the weight queues every WL_WPOLL turns: the x / h queues pace compute)
            invalidate_l1_cache();
            w_busy = push_weights() | forward_packet() | release_slots();
        }
        const uint32_t t1 = wall();
        const bool xs_busy = send_x_row();
        const uint32_t t2 = wall();
        bool ks_busy = push_x_rows() | push_landed_rows() | send_partials_up();
        const uint32_t tf = wall();
        const bool fwd_busy2 = forward_h_up();
        fwd_busy |= fwd_busy2;
        const uint32_t t3 = wall();
        if (fwd_busy2) {  // (busy time only)
            t_fwd += t3 - tf;
        }
        const bool h_busy = push_h_rows();
        const uint32_t t4 = wall();
        const uint32_t t_span[4] = {t1 - t0, t2 - t1, t3 - t2, t4 - t3};
        // (busy time: outputs / h leaders / weights, x row sends, x / landing / partials, h rows; t_fwd: forwarder)
        t_busy[0] += (y_busy || lead_busy || w_busy) ? t1 - t0 : 0;
        t_busy[1] += xs_busy ? t2 - t1 : 0;
        t_busy[2] += ks_busy ? tf - t2 : 0;
        t_busy[3] += h_busy ? t4 - t3 : 0;
        for (uint32_t i = 0; i < 4; ++i) {
            t_total[i] += t_span[i];
            t_max[i] = t_span[i] > t_max[i] ? t_span[i] : t_max[i];
        }
        if (!fwd_busy && x_walked >= total_x && x_published >= total_x && hu_part >= total_hd &&
            hu_published >= total_hd && !y_busy && !lead_busy && !w_busy && !xs_busy && !ks_busy && !h_busy &&
            gather_n >= order_len && gather_state == 0 && ks_done() && h_consumed >= total_rows &&
            y_written >= total_rows && (!h_leader || lead_row >= total_rows) && gu_pushed >= order_len &&
            dn_pushed >= order_len && entries_computed >= order_len && slots_done() &&
            (xs_row >= total_rows || !x_sender) && x_pushed >= total_x && x_credited >= total_x &&
            h_pushed >= total_rows) {
            break;
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    noc_async_posted_writes_flushed();
    // the posted row writes' fence: an acknowledged 4-B write into every DRAM bank (the output's spare rows from
    // WL_Y_FENCE, nobody reads them) after them on the same NoC and VC; its acks mean every row landed
    for (uint32_t i = 0; i < NUM_DRAM_BANKS; ++i) {
        noc_async_write(dest_l1, out_rows.get_noc_addr(WL_Y_FENCE + i), 4);
    }
    noc_async_write_barrier();
#ifndef WL_NO_FABRIC
    // mux teardown: every client disconnects; client 0 of each mux stops it once all others have. Every connection's
    // done signal goes out before any master waits: with one-way lanes two groups' masters each count the other
    // group's clients (its header-only channels), so a master waiting first would wait on the other's
    for (uint32_t d = 0; d < 2; ++d) {
        tt::tt_fabric::fabric_client_disconnect(mux[d]);
        if (!master[d]) {
            noc_semaphore_inc(get_noc_addr(term_x[d], term_y[d], term_sync[d]), 1);
            noc_async_atomic_barrier();
        }
    }
    for (uint32_t d = 0; d < 2; ++d) {
        if (master[d]) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(term_sync[d]), mux_clients - 1);
            tt::tt_fabric::fabric_endpoint_terminate(mux_x[d], mux_y[d], mux_term);
        }
    }
#endif
    // stamps: 48 / 49 unused (0), 58 packets forwarded, 59 credits sent, 470.. loop time a section, 474.. its longest
    // turn, 478 up-forwarder busy time, 480.. busy time a section, 484 loop time, 485 loop start
    volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(6));
    st[48] = 0;
    st[49] = 0;
    st[58] = n_fwd;
    st[478] = t_fwd;
    for (uint32_t i = 0; i < 4; ++i) {
        st[480 + i] = t_busy[i];
    }
    st[484] = wall() - t_start;
    st[485] = t_start;
    st[59] = n_credit;
    for (uint32_t i = 0; i < 4; ++i) {
        st[470 + i] = t_total[i];
        st[474 + i] = t_max[i];
    }
}
