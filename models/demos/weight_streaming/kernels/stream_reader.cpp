// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The expert stream (stream.py): a group core's NCRISC, NOC1 - every transfer that leaves the group's rectangle (DRAM,
// the fabric) or goes west / north inside it; the BRISC (stream_writer.cpp) keeps the rest on NOC0. Core (C, Y) of a
// 5 x 5 group, J = 5 C + Y; lane g. Loads the counts and the lane's slot table, connects to the lane's muxes, then a
// non-blocking loop over:
//   weights (the lane's slot table, schedule.make_tables): each of the K slots holds its occupants in turn.
//     QO: the chip's own experts read from DRAM into their slots, RD chunk reads in flight (WARR counts the arrived
//         packets; an own expert enters its slot once its previous occupant is freed: FREEW).
//     QF: every arrived packet of an occupant forwarded through the direction's mux into the same core and slot of the
//         next chip (a fused write + increment of that slot's WARR); the first packet only once that slot has freed
//         the occupant before (CRED, from the next chip).
//     QW: the compute's weight CBs (gate/up CB 1, down CB 3) pushed as the occupant's packets arrive; an occupant is
//         done once the compute popped both.
//     QR: a done and fully forwarded occupant frees its slot: the credit one hop back (a header-only packet to the
//         previous chip's CRED, or FREEW for the chip's own next expert), and the slot's next occupant is loaded.
//   x: Q1 gathers this core's expert rows (q % 5 == C) from the row-major x in DRAM into CB 7 (its K slice, via the
//     token lists; with STREAM_XW (StreamConfig.x_reads) at most that many row reads in flight, else a row tile's 32
//     at once); QX sends the tilized rows the BRISC published to the cores of the row west of column C; QB pushes
//     x ring rows into CB 0 as they arrive and credits the row's cores with the rows consumed.
//   partials: QP sends the row's partials to the owners above row Y (PAVAIL / PDONE with the BRISC); QL (owners)
//     pushes a landing slot (CB 4) once all 5 contributions are in and credits the rows above.
//   h: QA (owners) sends the h tile of row q to slot q % NS of the hub's h ring at index 4 C + Y, then its flag, once
//     the hub freed row q - NS (HCRED word 0); QH pushes h ring rows (CB 2) as the hub's multicast flag arrives and
//     reports the rows consumed to the hub (HCONS word J); QZ (hub) frees rows = min(consumed, multicast) -> HCRED of
//     the 20 owners.
//   QY: each row of a down row tile (CB 17, pack-untilized) to its result row (the expert's destination list), at this
//     core's down columns, posted; the writes are fenced at the end (STREAM_FENCE_ROW: the result buffer's spare rows).
// CT: 0 KSL, 1 DCOLS, 2 OWN, 3 x ring rows, 4 x ring, 5 x flags, 6 x credits, 7 x tile bytes,
//     8 landing slots, 9 landing ring, 10 landing flags, 11 landing credits, 12 partial tile bytes,
//     13 partial ring rows, 14 partial ring (CB 18), 15 scratch words, 16 KTD, 17 NS, 18 h ring, 19 HFLAGS, 20 HCOLF,
//     21 HCRED, 22 HCONS, 23 h tile bytes, 24 K (slots), 25 weight slots, 26 WARR, 27 CRED, 28 FREEW, 29 CHT,
//     30 weight tile bytes, 31 PKE (chunks an expert), 32 RD, 33 counts (L1), 34 slot table (L1),
//     35 table page bytes, 36 RMAX, 37 x row bytes, 38 lists (L1), 39 NEXP, 40 HT, 41 the muxes' buffers a channel,
//     then TensorAccessorArgs of the result buffer, x, the token lists, the counts, the tables, the own slices, the
//     destination lists.
// RT: 0 J, 1 g, 2 the lane's experts, 3 result buffer, 4 DS (first down column), 5 mesh id, 6 / 7 the direction-d
//     neighbour: chip id | (this lane's core J there: x | y << 8) << 8 (a chip may hold a lane on another rectangle
//     than its neighbours: stream.place_lanes), 8-12 the group's NoC columns, 13-17 its NoC rows, 18 x, 19 token lists,
//     20 counts, 21 K0 (first K tile), 22 tables, 23 own slices, 24 CH0 (first chunk), 25 destination lists, then the
//     fabric mux V2 client args (FabricMuxV2Sender, 12 words) of direction 0 and 1 (with one-way lanes direction 1 a
//     header-only channel of the partner lane's mux).
#include "api/dataflow/dataflow_api.h"
#include "mclink.hpp"
#include "rowts.hpp"
#ifndef STREAM_NOFAB
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_v2_sender.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/mesh/api.h"
using namespace tt::tt_fabric::mesh::experimental;
#endif

#ifndef STREAM_ABL
#define STREAM_ABL 0  // (scratch ablations: stream.py WS_ABL)
#endif

// STREAM_SWAP (scratch): NOC1 carries no DRAM read responses, so the hub's h multicast moves to NOC1: the hub is
// core 24 (the group's NOC1 multicast start corner) and multicasts from this NCRISC (QM); the DRAM reads (x gather, own
// weights, destination lists) and every send east / south to the hub move to the BRISC on NOC0 (stream_writer.cpp):
// this core leaves its consumed-row count (HCONS, scratch word 12) and its x credit for the columns east of it (word
// 13) for the BRISC to forward, and takes the row tiles' destination lists from the BRISC's 2-slot ring (word 14 the
// lists in, word 15 the lists used). Every transfer of this RISC stays inside the group or leaves it.
#ifdef STREAM_SWAP
constexpr uint32_t HUB = 24;
constexpr bool SWAP = true;
#else
constexpr uint32_t HUB = 0;
constexpr bool SWAP = false;
#endif

constexpr uint32_t xr_cb = tt::CBIndex::c_0;
constexpr uint32_t w_cb = tt::CBIndex::c_1;
constexpr uint32_t hr_cb = tt::CBIndex::c_2;
constexpr uint32_t wd_cb = tt::CBIndex::c_3;
constexpr uint32_t land_cb = tt::CBIndex::c_4;
constexpr uint32_t xrm_cb = tt::CBIndex::c_7;
constexpr uint32_t h_cb = tt::CBIndex::c_16;
constexpr uint32_t y_cb = tt::CBIndex::c_17;

void kernel_main() {
    constexpr uint32_t KSL = get_compile_time_arg_val(0), DCOLS = get_compile_time_arg_val(1);
    constexpr bool OWN = get_compile_time_arg_val(2) != 0;
    constexpr uint32_t NXR = get_compile_time_arg_val(3), xring = get_compile_time_arg_val(4);
    constexpr uint32_t xflags = get_compile_time_arg_val(5), xcred = get_compile_time_arg_val(6);
    constexpr uint32_t xtile = get_compile_time_arg_val(7), D = get_compile_time_arg_val(8);
    constexpr uint32_t land = get_compile_time_arg_val(9), lflags = get_compile_time_arg_val(10);
    constexpr uint32_t lcred = get_compile_time_arg_val(11), ptile = get_compile_time_arg_val(12);
    constexpr uint32_t PD = get_compile_time_arg_val(13), pring = get_compile_time_arg_val(14);
    constexpr uint32_t scr = get_compile_time_arg_val(15), KTD = get_compile_time_arg_val(16);
    constexpr uint32_t NS = get_compile_time_arg_val(17), hring = get_compile_time_arg_val(18);
    constexpr uint32_t hflags = get_compile_time_arg_val(19), hcolf = get_compile_time_arg_val(20);
    constexpr uint32_t hcred = get_compile_time_arg_val(21), hcons = get_compile_time_arg_val(22);
    constexpr uint32_t htile = get_compile_time_arg_val(23), K = get_compile_time_arg_val(24);
    constexpr uint32_t wring = get_compile_time_arg_val(25), warr_addr = get_compile_time_arg_val(26);
    constexpr uint32_t cred_addr = get_compile_time_arg_val(27), freew_addr = get_compile_time_arg_val(28);
    constexpr uint32_t CHT = get_compile_time_arg_val(29), wtile = get_compile_time_arg_val(30);
    constexpr uint32_t PKE = get_compile_time_arg_val(31), RD = get_compile_time_arg_val(32);
    constexpr uint32_t counts_l1 = get_compile_time_arg_val(33), table_l1 = get_compile_time_arg_val(34);
    constexpr uint32_t TB = get_compile_time_arg_val(35), RMAX = get_compile_time_arg_val(36);
    constexpr uint32_t xrow = get_compile_time_arg_val(37), idx_l1 = get_compile_time_arg_val(38);
    constexpr uint32_t NEXP = get_compile_time_arg_val(39), HT = get_compile_time_arg_val(40);
    constexpr uint8_t mux_nbuf = get_compile_time_arg_val(41);
    constexpr auto oargs = TensorAccessorArgs<42>();
    constexpr auto xargs = TensorAccessorArgs<oargs.next_compile_time_args_offset()>();
    constexpr auto iargs = TensorAccessorArgs<xargs.next_compile_time_args_offset()>();
    constexpr auto cargs = TensorAccessorArgs<iargs.next_compile_time_args_offset()>();
    constexpr auto targs = TensorAccessorArgs<cargs.next_compile_time_args_offset()>();
    constexpr auto wargs = TensorAccessorArgs<targs.next_compile_time_args_offset()>();
    constexpr auto dargs = TensorAccessorArgs<wargs.next_compile_time_args_offset()>();
    constexpr uint32_t NR = 5, NCOL = 5, NOWN = 4, PC = 4, NW = 8, LT = 2 * NR, NH = NOWN * NCOL;
    constexpr uint32_t WGU = KSL * NW, WDN = KTD * DCOLS;  // a slice's gate/up and down tiles
    constexpr uint32_t GU_PK = WGU / CHT, PK = (WGU + WDN) / CHT;
    static_assert(WGU % CHT == 0 && WDN % CHT == 0);
    static_assert(K <= 7 && RD >= 1 && RD <= 8);
    // NoC transaction ids: the own chunk reads 1 .. RD, the destination lists Y_TRID, the x gather GTRID
    constexpr uint32_t Y_TRID = 0xD, GTRID = 15;
    static_assert(RD < Y_TRID);

    const uint32_t J = get_arg_val<uint32_t>(0), g = get_arg_val<uint32_t>(1), nexp_g = get_arg_val<uint32_t>(2);
    const uint32_t DS = get_arg_val<uint32_t>(4);
    const uint16_t my_mesh = get_arg_val<uint32_t>(5);
    const uint8_t nchip[2] = {(uint8_t)get_arg_val<uint32_t>(6), (uint8_t)get_arg_val<uint32_t>(7)};
    const uint32_t nbx[2] = {(get_arg_val<uint32_t>(6) >> 8) & 0xFF, (get_arg_val<uint32_t>(7) >> 8) & 0xFF};
    const uint32_t nby[2] = {get_arg_val<uint32_t>(6) >> 16, get_arg_val<uint32_t>(7) >> 16};
    uint32_t cx[NCOL], ry[NR];
    for (uint32_t i = 0; i < NCOL; ++i) {
        cx[i] = get_arg_val<uint32_t>(8 + i);
    }
    for (uint32_t i = 0; i < NR; ++i) {
        ry[i] = get_arg_val<uint32_t>(13 + i);
    }
    const uint32_t C = J / NR, Y = J % NR;
    const uint32_t hubx = cx[HUB / NR], huby = ry[HUB % NR];
    const uint32_t K0 = get_arg_val<uint32_t>(21), CH0 = get_arg_val<uint32_t>(24);
    const auto os = TensorAccessor(oargs, get_arg_val<uint32_t>(3), HT * 64);
    // STREAM_OSIDE (StreamConfig.oside, EP-4's O layout): result row d at page (d >> 2) 8 + 4 side + (d & 3), with 2 at
    // (d / 3) 8 + 4 side + 1 + d % 3 (three banks a side); side 1 on the chip's east half (logical x >= 6), whose DRAM
    // column is next to it; 3 as 1 with the sides swapped (each half writes the far DRAM column: a control)
#if defined(STREAM_OSIDE)
    const uint32_t oside4 = (get_absolute_logical_x() >= 6) != (STREAM_OSIDE == 3) ? 4 : 0;  // (3: sides swapped)
#if STREAM_OSIDE == 2
    auto orow = [oside4](uint32_t d) { return (d / 3) * 8 + oside4 + 1 + d % 3; };
#else
    auto orow = [oside4](uint32_t d) { return (d >> 2) * 8 + oside4 + (d & 3); };
#endif
#else
    auto orow = [](uint32_t d) { return d; };
#endif
    const auto xs = TensorAccessor(xargs, get_arg_val<uint32_t>(18), xrow);
    const auto is = TensorAccessor(iargs, get_arg_val<uint32_t>(19), RMAX * 32 * 4);
    const auto cs = TensorAccessor(cargs, get_arg_val<uint32_t>(20), NEXP * 4);
    const auto ts = TensorAccessor(targs, get_arg_val<uint32_t>(22), TB);
    const auto ws = TensorAccessor(wargs, get_arg_val<uint32_t>(23), wtile);
    const auto dls = TensorAccessor(dargs, get_arg_val<uint32_t>(25), RMAX * 32 * 4);
    constexpr uint32_t MUX_RT = 26;  // (the mux client args: 12 a direction)
    auto W = [](uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); };

    // ---- the counts and this lane's slot table (word 0 of the counts tells the BRISC and the compute they are in)
    volatile tt_l1_ptr uint32_t* counts = W(counts_l1);
    noc_async_read_page(0, cs, counts_l1 + 64);
    noc_async_read_page(g, ts, table_l1);
    noc_async_read_barrier();
    counts[0] = 1;
    volatile tt_l1_ptr uint32_t* tab = W(table_l1);
    volatile tt_l1_ptr uint32_t* order = tab + 16;  // (compute order: expert | slot << 16 | overlap << 24)
    auto rows_of = [&](uint32_t n) { return (counts[16 + (order[n] & 0xFFFF)] + 31) / 32; };
    uint32_t total_rows = 0;
    for (uint32_t n = 0; n < nexp_g; ++n) {
        total_rows += rows_of(n);
    }
    RTS_INIT(total_rows);

    // ---- the mux connections (index d: to the next chip in direction d), packet headers (STREAM_NOFAB: one chip,
    // config.chip_stream - every occupant the chip's own, nothing forwarded, a freed slot's next occupant is FREEW)
#ifndef STREAM_NOFAB
    tt::tt_fabric::FabricMuxV2Sender<false, mux_nbuf> mux[2];
    {
        size_t a_ = MUX_RT;
        for (uint32_t d = 0; d < 2; ++d) {
            mux[d] = tt::tt_fabric::FabricMuxV2Sender<false, mux_nbuf>::build_from_args(a_);
        }
        for (uint32_t d = 0; d < 2; ++d) {
            mux[d].open();
        }
    }
    PacketHeaderPool::reset();
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr[2] = {
        PacketHeaderPool::allocate_header(), PacketHeaderPool::allocate_header()};
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hcr = PacketHeaderPool::allocate_header();
#endif

    // ---- slots: current occupant (its table entry cached), packets sent a direction, computed
    volatile tt_l1_ptr uint32_t* warr = W(warr_addr);
    volatile tt_l1_ptr uint32_t* cred = W(cred_addr);
    volatile tt_l1_ptr uint32_t* freew = W(freew_addr);
    uint32_t occ[K] = {}, sent[K][2] = {}, cur_e[K], cur_fwd[K], cur_nk[K], cur_dst[K][2], base[K];
    bool live[K], done_c[K] = {};
    auto load = [&](uint32_t s) {
        live[s] = occ[s] < tab[1 + s];
        base[s] = PK * occ[s];
        if (live[s]) {
            // entry: w0 = expert | kind << 16 | forward directions << 18 | next occupant's kind << 20, w1 / w2 the
            // next chip's (slot | occupant << 3) a direction, w3 the own expert's index in the slices
            volatile tt_l1_ptr uint32_t* en = tab + tab[1 + K + s] + 4 * occ[s];
            const uint32_t w0 = en[0];
            cur_e[s] = w0 & 0xFFFF;
            cur_fwd[s] = (w0 >> 18) & 3;
            cur_nk[s] = (w0 >> 20) & 3;
            cur_dst[s][0] = en[1];
            cur_dst[s][1] = en[2];
        } else {
            cur_e[s] = 0xFFFF;
            cur_fwd[s] = cur_nk[s] = 0;
        }
    };
    for (uint32_t s = 0; s < K; ++s) {
        load(s);
    }
    auto slot_addr = [&](uint32_t s, uint32_t u) {  // packet u of slot s in this core's L1 (same on every chip)
        return u < GU_PK ? wring + (s * WGU + u * CHT) * wtile
                         : wring + (K * WGU + s * WDN + (u - GU_PK) * CHT) * wtile;
    };

    // ---- QW: the compute's weight CBs
    uint32_t w_n = 0, w_dn = 0, freed = 0, gu_pages = 0, dn_pages = 0;
    const uintptr_t gu_ack = (uintptr_t)get_cb_tiles_acked_ptr(w_cb), dn_ack = (uintptr_t)get_cb_tiles_acked_ptr(wd_cb);
    uint16_t gu_last = (uint16_t)reg_read(gu_ack), dn_last = (uint16_t)reg_read(dn_ack);
    auto qw = [&]() -> bool {
        bool did = false;
        if (w_n < nexp_g) {
            const uint32_t o = order[w_n], s = (o >> 16) & 0xFF;
            if (cur_e[s] == (o & 0xFFFF) && warr[s * 4] >= base[s] + GU_PK && cb_pages_reservable_at_back(w_cb, WGU)) {
                cb_reserve_back(w_cb, WGU);
                cb_push_back(w_cb, WGU);
                ++w_n;
                did = true;
            }
        }
        if (w_dn < w_n) {
            const uint32_t o = order[w_dn], s = (o >> 16) & 0xFF;
            if (cur_e[s] == (o & 0xFFFF) && warr[s * 4] >= base[s] + PK && cb_pages_reservable_at_back(wd_cb, WDN)) {
                cb_reserve_back(wd_cb, WDN);
                cb_push_back(wd_cb, WDN);
                ++w_dn;
                did = true;
            }
        }
        const uint16_t a = (uint16_t)reg_read(gu_ack), b = (uint16_t)reg_read(dn_ack);
        gu_pages += (uint16_t)(a - gu_last);
        dn_pages += (uint16_t)(b - dn_last);
        gu_last = a;
        dn_last = b;
        uint32_t f = gu_pages / WGU;
        if (dn_pages / WDN < f) {
            f = dn_pages / WDN;
        }
        while (freed < f) {
            done_c[(order[freed] >> 16) & 0xFF] = true;
            ++freed;
            did = true;
        }
        return did;
    };
    // ---- QF: forwards (round robin over slots and directions)
    uint32_t rr = 0;
    auto qf = [&]() -> bool {
#ifdef STREAM_NOFAB
        return false;
#else
        for (uint32_t t = 0; t < 2 * K; ++t) {
            const uint32_t s = (rr + t) % K, d = ((rr + t) / K) % 2;
            if (!((cur_fwd[s] >> d) & 1) || sent[s][d] >= PK) {
                continue;
            }
            const uint32_t u = sent[s][d];
            if (warr[s * 4] < base[s] + u + 1) {
                continue;
            }
            const uint32_t s2 = cur_dst[s][d] & 7, k2 = cur_dst[s][d] >> 3;
            if (u == 0 && cred[(d * K + s2) * 4] < k2) {
                continue;
            }
            if (!mux[d].has_space_for_packet()) {
                continue;
            }
            noc_async_writes_flushed();  // (the previous send's header and payload out of L1)
            fabric_unicast_noc_fused_unicast_with_atomic_inc(
                &mux[d],
                hdr[d],
                nchip[d],
                my_mesh,
                slot_addr(s, u),
                CHT * wtile,
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    get_noc_addr(nbx[d], nby[d], slot_addr(s2, u)),
                    get_noc_addr(nbx[d], nby[d], warr_addr + s2 * 16),
                    1,
                    false});
            ++sent[s][d];
            rr = rr + t + 1;
            return true;
        }
        return false;
#endif
    };
    // ---- QR: a computed, fully forwarded occupant frees its slot
    auto qr = [&]() -> bool {
        bool did = false;
        for (uint32_t s = 0; s < K; ++s) {
            if (!live[s] || !done_c[s]) {
                continue;
            }
            const uint32_t fwd = cur_fwd[s];
            if (((fwd & 1) && sent[s][0] < PK) || ((fwd & 2) && sent[s][1] < PK)) {
                continue;
            }
            // (the next occupant's kind: 1 the chip's own (FREEW), 2 / 3 arriving on direction 0 / 1 (a credit back
            // on the other direction's connection))
            const uint32_t nk = cur_nk[s], next = occ[s] + 1;
#ifndef STREAM_NOFAB
            if (nk >= 2 && !mux[1 - (nk - 2)].has_space_for_packet()) {
                continue;
            }
#endif
            noc_async_writes_flushed();  // (every forward of the slot has left L1 before it is refilled)
            if (nk == 1) {
                freew[s * 4] = next;
            }
#ifndef STREAM_NOFAB
            else if (nk >= 2) {
                const uint32_t d = nk - 2;
                fabric_unicast_noc_unicast_inline_write(
                    &mux[1 - d],
                    hcr,
                    nchip[1 - d],
                    my_mesh,
                    tt::tt_fabric::NocUnicastInlineWriteCommandHeader{
                        get_noc_addr(nbx[1 - d], nby[1 - d], cred_addr + (d * K + s) * 16), next});
            }
#endif
            occ[s] = next;
            sent[s][0] = sent[s][1] = 0;
            done_c[s] = false;
            load(s);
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

    // ---- QB: x ring pushes + credits to the row
    uint32_t b_s = 0, x_pages = 0, x_cred = 0;
    const uintptr_t xacked = (uintptr_t)get_cb_tiles_acked_ptr(xr_cb);
    uint16_t x_last = (uint16_t)reg_read(xacked);
    auto qb = [&]() -> bool {
        bool did = false;
        if (b_s < total_rows && cb_pages_reservable_at_back(xr_cb, KSL)) {
            invalidate_l1_cache();
            if (*W(xflags + (b_s % NXR) * 16) >= b_s + 1) {
                cb_reserve_back(xr_cb, KSL);
                cb_push_back(xr_cb, KSL);
                RTS(8, b_s);
                ++b_s;
                did = true;
            }
        }
        const uint16_t a = (uint16_t)reg_read(xacked);
        x_pages += (uint16_t)(a - x_last);
        x_last = a;
        if (x_pages / KSL > x_cred) {
            x_cred = x_pages / KSL;
            *W(xcred + C * 16) = x_cred;
#ifdef STREAM_SWAP
            for (uint32_t t = 0; t < C; ++t) {
                noc_inline_dw_write(get_noc_addr(cx[t], ry[Y], xcred + C * 16), x_cred);
            }
            *W(scr + 13 * 16) = x_cred;  // (the BRISC: the columns east)
#else
            for (uint32_t t = 1; t < NCOL; ++t) {
                noc_inline_dw_write(get_noc_addr(cx[(C + t) % NCOL], ry[Y], xcred + C * 16), x_cred);
            }
#endif
            did = true;
        }
        return did;
    };

    // ---- QL (owners): landing slots into CB 4, credits to the rows above (the BRISC credits those below)
    uint32_t l_q = 0, l_pages = 0, l_cons = 0;
    const uintptr_t lacked = (uintptr_t)get_cb_tiles_acked_ptr(land_cb);
    uint16_t l_last = (uint16_t)reg_read(lacked);
    auto ql = [&]() -> bool {
        if constexpr (!OWN) {
            return false;
        }
        bool did = false;
        if (l_q < total_rows && cb_pages_reservable_at_back(land_cb, LT)) {
            invalidate_l1_cache();
            bool all = true;
            for (uint32_t k = 0; k < NR && all; ++k) {
                all = *W(lflags + ((l_q % D) * NR + k) * 16) >= l_q + 1;
            }
            if (all) {
                cb_reserve_back(land_cb, LT);
                cb_push_back(land_cb, LT);
                RTS(7, l_q);
                ++l_q;
                did = true;
            }
        }
        const uint16_t a = (uint16_t)reg_read(lacked);
        l_pages += (uint16_t)(a - l_last);
        l_last = a;
        if (l_pages / LT > l_cons) {
            l_cons = l_pages / LT;
            *W(lcred + Y * 16) = l_cons;
            for (uint32_t o = 0; o < Y; ++o) {
                noc_inline_dw_write(get_noc_addr(cx[C], ry[o], lcred + Y * 16), l_cons);
            }
            did = true;
        }
        return did;
    };

    // ---- QP: partials to the owners above this row (the BRISC sends to those at and below)
    const uint32_t nup = Y < NOWN ? Y : NOWN;
    uint32_t pq = 0, po = 0;
    auto qp = [&]() -> bool {
        if (pq >= total_rows) {
            return false;
        }
        invalidate_l1_cache();
        if (*W(scr + 4 * 16) < pq + 1) {  // PAVAIL
            return false;
        }
        if (po == 0) {
            *W(scr + 7 * 16) = pq + 1;
        }
        const uint32_t src = pring + (pq % PD) * NW * ptile, s = pq % D;
        bool did = false;
        while (po < nup) {
            if (pq >= D && *W(lcred + po * 16) < pq - D + 1) {
                return did;
            }
            noc_async_write(
                src + 2 * po * ptile, get_noc_addr(cx[C], ry[po], land + (s * LT + 2 * Y) * ptile), 2 * ptile);
            noc_async_write(scr + 7 * 16, get_noc_addr(cx[C], ry[po], lflags + (s * NR + Y) * 16), 4);
            ++po;
            did = true;
        }
        noc_async_writes_flushed();
        *W(scr + 5 * 16) = pq + 1;  // PDONE
        RTS(6, pq);
        ++pq;
        po = 0;
        return true;
    };
    // ---- QA (owners): h tile of row q -> the hub's ring slot q % NS, then its flag
    uint32_t a_q = 0;
    const uint32_t hidx = PC * C + Y;
    auto qa = [&]() -> bool {
#ifdef STREAM_SWAP
        return false;  // (the BRISC's)
#endif
        if constexpr (!OWN) {
            return false;
        }
        if (a_q >= total_rows || !cb_pages_available_at_front(h_cb, 1)) {
            return false;
        }
        if (a_q >= NS) {
            invalidate_l1_cache();
            if (*W(hcred) < a_q - NS + 1) {
                return false;
            }
        }
        const uint32_t s = a_q % NS;
        *W(scr + 6 * 16) = a_q + 1;
        noc_async_write(get_read_ptr(h_cb), get_noc_addr(hubx, huby, hring + (s * KTD + hidx) * htile), htile);
        noc_async_write(scr + 6 * 16, get_noc_addr(hubx, huby, hflags + (s * NH + hidx) * 16), 4);
        noc_async_writes_flushed();
        cb_pop_front(h_cb, 1);
        RTS(11, a_q);
        ++a_q;
        return true;
    };
    // ---- QH: h ring rows from the hub's multicast; consumed counts to the hub
    uint32_t h_q = 0, h_pages = 0, h_cons = 0;
    const uintptr_t hacked = (uintptr_t)get_cb_tiles_acked_ptr(hr_cb);
    uint16_t h_last = (uint16_t)reg_read(hacked);
    auto qh = [&]() -> bool {
        bool did = false;
        if (h_q < total_rows && cb_pages_reservable_at_back(hr_cb, KTD)) {
            invalidate_l1_cache();
            if (*W(hcolf + (h_q % NS) * NCOL * 16) >= h_q + 1) {
                cb_reserve_back(hr_cb, KTD);
                cb_push_back(hr_cb, KTD);
                RTS(9, h_q);
                ++h_q;
                did = true;
            }
        }
        const uint16_t a = (uint16_t)reg_read(hacked);
        h_pages += (uint16_t)(a - h_last);
        h_last = a;
        if (h_pages / KTD > h_cons) {
            h_cons = h_pages / KTD;
            if (J == HUB) {
                *W(hcons + J * 16) = h_cons;
            } else {
#ifdef STREAM_SWAP
                *W(scr + 12 * 16) = h_cons;  // (the BRISC forwards it east / south to the hub)
#else
                noc_inline_dw_write(get_noc_addr(hubx, huby, hcons + J * 16), h_cons);
#endif
            }
            did = true;
        }
        return did;
    };
    // ---- QZ (hub): rows freed in the hub's ring -> every owner
    uint32_t z_sent = 0;
    auto qz = [&]() -> bool {
        if (J != HUB || z_sent >= total_rows) {
            return false;
        }
        invalidate_l1_cache();
        uint32_t f = *W(scr + 3 * 16);  // (rows the BRISC multicast)
        if (h_cons < f) {
            f = h_cons;
        }
        if (f <= z_sent) {
            return false;
        }
        *W(hcred) = f;
        for (uint32_t c = 0; c < NCOL; ++c) {
            for (uint32_t o = 0; o < NOWN; ++o) {
                if (c * NR + o != HUB) {
                    noc_inline_dw_write(get_noc_addr(cx[c], ry[o], hcred), f);
                }
            }
        }
        z_sent = f;
        return true;
    };

    // ---- QM (STREAM_SWAP, hub): h row q multicast to the group on NOC1 (from its start corner), once its 20 tiles are
    // in slot q % NS of the hub's ring (HFLAGS) and every core consumed row q - NS (HCONS); rows sent -> scratch word 3
    uint32_t m_q = 0;
    McastGate mgate;
    auto qm = [&]() -> bool {
#ifndef STREAM_SWAP
        return false;
#else
        constexpr uint32_t GC = NR * NCOL;
        if (J != HUB || m_q >= total_rows) {
            return false;
        }
        if (!mgate.ready(noc_index)) {  // (BH-85: kernels/mclink.hpp)
            return false;
        }
        const uint32_t s = m_q % NS;
        invalidate_l1_cache();
        for (uint32_t i = 0; i < NH; ++i) {
            if (*W(hflags + (s * NH + i) * 16) < m_q + 1) {
                return false;
            }
        }
        if (m_q >= NS) {
            for (uint32_t k = 0; k < GC; ++k) {
                if (*W(hcons + k * 16) < m_q - NS + 1) {
                    return false;
                }
            }
        }
        RTS(12, m_q);
        *W(scr + 2 * 16) = m_q + 1;
        const uint32_t slot = hring + s * KTD * htile;
        const uint32_t x0 = cx[0], y0 = ry[0], x1 = cx[NCOL - 1], y1 = ry[NR - 1];
        if constexpr (WS_MC_LINKED) {
            noc_async_writes_flushed();  // (nothing else of this RISC's in flight during the linked chain)
        }
        noc_async_write_multicast_loopback_src(
            slot, get_noc_multicast_addr(x1, y1, x0, y0, slot), KTD * htile, GC, WS_MC_LINKED);
        noc_async_write_multicast_loopback_src(
            scr + 2 * 16, get_noc_multicast_addr(x1, y1, x0, y0, hcolf + s * NCOL * 16), 4, GC, false);
        mgate.issued(noc_index);
        noc_async_writes_flushed();
        *W(scr + 3 * 16) = m_q + 1;
        RTS(13, m_q);
        ++m_q;
        return true;
#endif
    };

    // ---- QY: each row of a down row tile to its result row, at this core's columns: a state machine (0: next row
    // tile, 1: its 32 destinations requested, 2: its rows written); the destinations are read on their own transaction
    // id, the row writes are posted, and CB 17's pages are freed once the writes have left
    constexpr uint32_t seg = DCOLS * 64;  // a row's bytes at this core's columns
#ifdef STREAM_SWAP
    uint32_t dst_l1 = idx_l1 + 256;  // (the BRISC's ring: slot n % 2 at idx_l1 + 256 + 128 (n % 2))
#else
    constexpr uint32_t dst_l1 = idx_l1 + 256;
#endif
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_l1);
    uint32_t drained = 0, d_n = 0, d_r = 0, y_state = 0;
    auto qy = [&]() -> bool {
        if (y_state == 2) {
            if (!ncrisc_noc_posted_writes_sent(noc_index)) {
                return false;
            }
#ifdef STREAM_SPLITW
            invalidate_l1_cache();
            if (*W(scr + 14 * 16) < drained + 1) {  // (the BRISC's far-half rows of this row tile have left)
                return false;
            }
#endif
            cb_pop_front(y_cb, DCOLS);
            RTS(10, drained);
            ++d_r;
            ++drained;
#ifdef STREAM_SWAP
            *W(scr + 15 * 16) = drained;  // (the list slot is the BRISC's again)
#endif
            y_state = 0;
            return true;
        }
        if (y_state == 1) {
#ifdef STREAM_SWAP
            invalidate_l1_cache();
            if (*W(scr + 14 * 16) < drained + 1) {  // (the BRISC's list of this row tile is in)
                return false;
            }
            dst_l1 = idx_l1 + 256 + 128 * (drained % 2);
            dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_l1);
#else
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, Y_TRID)) {
                return false;
            }
#endif
            invalidate_l1_cache();
            if (!cb_pages_available_at_front(y_cb, DCOLS)) {
                return false;
            }
            uint32_t l1 = get_read_ptr(y_cb);
            const uint32_t m = counts[16 + (order[d_n] & 0xFFFF)] - d_r * 32;
            const uint32_t nr = m < 32 ? m : 32;
            if constexpr (STREAM_ABL & 128) {  // (scratch ablation: the same writes into this core's own L1)
                for (uint32_t r = 0; r < nr; ++r, l1 += seg) {
                    noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(l1, get_noc_addr(l1), seg);
                }
            } else if constexpr (STREAM_ABL & 512) {  // (scratch: each row to a bank on this core's half, timing only)
                const uint32_t side = get_absolute_logical_x() >= 6 ? 4 : 0;
                for (uint32_t r = 0; r < nr; ++r, l1 += seg) {
                    const uint32_t pg = (dst[r] & ~7u) | (dst[r] & 3u) | side;
                    noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(l1, os.get_noc_addr(pg, DS * 64), seg);
                }
            } else if constexpr (!(STREAM_ABL & 32)) {  // (scratch ablation: stream.py WS_ABL)
#ifdef STREAM_SPLITW
                // (WS_SPLITW: this core's near-half rows here on NOC1; the far-half ones by the BRISC on NOC0)
                const uint32_t side = get_absolute_logical_x() >= 6 ? 4 : 0;
                *W(scr + 12 * 16) = l1;
                *W(scr + 13 * 16) = ((drained + 1) << 8) | nr;
                for (uint32_t r = 0; r < nr; ++r, l1 += seg) {
                    if ((dst[r] & 4) == side) {
                        noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(l1, os.get_noc_addr(dst[r], DS * 64), seg);
                    }
                }
#else
                for (uint32_t r = 0; r < nr; ++r, l1 += seg) {
                    noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(l1, os.get_noc_addr(orow(dst[r]), DS * 64), seg);
                }
#endif
            }
            y_state = 2;
            return true;
        }
        if (drained >= total_rows) {
            return false;
        }
        while (d_r >= rows_of(d_n)) {
            ++d_n;
            d_r = 0;
        }
#ifndef STREAM_SWAP
        noc_async_read_set_trid(Y_TRID);
        noc_async_read(dls.get_noc_addr(order[d_n] & 0xFFFF) + d_r * 128, dst_l1, 128);
        noc_async_read_set_trid(0);
#endif
        y_state = 1;
        return true;
    };
    // ---- Q1: x gather - this core's rows (q % 5 == C) of each expert, its K slice, into CB 7: a state machine (0:
    // next row, 1: its 32 token ids requested, 2: its token rows requested)
    const uint32_t koff = K0 * 64;
    uint32_t g_n = 0, g_r = 0, g_q = 0, g_state = 0;
#ifndef STREAM_XW
#define STREAM_XW 0
#endif
    uint32_t g_i = 0, g_l1 = 0;  // (STREAM_XW: the row tile's reads issued, the next one's L1)
    auto q1 = [&]() -> bool {
#ifdef STREAM_SWAP
        return false;  // (the BRISC's)
#endif
        // (at most STREAM_XW token rows in flight; the scratch ablations that change the x reads use the old path)
        if (STREAM_XW > 0 && !(STREAM_ABL & (64 | 256 | 2048 | 16384)) && g_state == 1) {
            if (g_i == 0) {
                if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, GTRID)) {
                    return false;
                }
                cb_reserve_back(xrm_cb, KSL);
                g_l1 = get_write_ptr(xrm_cb);
            }
            volatile tt_l1_ptr uint32_t* idx = W(idx_l1);
            bool did = false;
            noc_async_read_set_trid(GTRID);
            while (g_i < 32 &&
                   NOC_MAX_TRANSACTION_ID_COUNT - noc_available_transactions(noc_index, GTRID) < STREAM_XW) {
                noc_async_read(xs.get_noc_addr(idx[g_i]) + koff, g_l1, KSL * 64);
                g_l1 += KSL * 64;
                ++g_i;
                did = true;
            }
            noc_async_read_set_trid(0);
            if (g_i == 32) {
                g_i = 0;
                g_state = 2;
            }
            return did;
        }
        if (g_state == 1) {
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, GTRID)) {
                return false;
            }
            volatile tt_l1_ptr uint32_t* idx = W(idx_l1);
            cb_reserve_back(xrm_cb, KSL);
            uint32_t l1 = get_write_ptr(xrm_cb);
            noc_async_read_set_trid(GTRID);
            if constexpr (STREAM_ABL & 256) {  // (scratch ablation: the same reads from this core's own L1)
                for (uint32_t i = 0; i < 32; ++i, l1 += KSL * 64) {
                    noc_async_read(get_noc_addr(l1), l1, KSL * 64);
                }
            } else if constexpr (STREAM_ABL & 16384) {  // (scratch, timing only: rows, far half)
                const uint32_t far = get_absolute_logical_x() >= 6 ? 0 : 4;
                for (uint32_t i = 0; i < 32; ++i, l1 += KSL * 64) {
                    noc_async_read(xs.get_noc_addr((idx[i] & ~7u) | (idx[i] & 3u) | far) + koff, l1, KSL * 64);
                }
            } else if constexpr (STREAM_ABL & 2048) {  // (scratch, timing only: rows, near half)
                const uint32_t side = get_absolute_logical_x() >= 6 ? 4 : 0;
                for (uint32_t i = 0; i < 32; ++i, l1 += KSL * 64) {
                    noc_async_read(xs.get_noc_addr((idx[i] & ~7u) | (idx[i] & 3u) | side) + koff, l1, KSL * 64);
                }
            } else if constexpr (!(STREAM_ABL & 64)) {
                for (uint32_t i = 0; i < 32; ++i, l1 += KSL * 64) {
                    noc_async_read(xs.get_noc_addr(idx[i]) + koff, l1, KSL * 64);
                }
            }
            noc_async_read_set_trid(0);
            g_state = 2;
            return true;
        }
        if (g_state == 2) {
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, GTRID)) {
                return false;
            }
            cb_push_back(xrm_cb, KSL);
            ++g_r;
            ++g_q;
            g_state = 0;
            return true;
        }
        while (true) {
            while (g_n < nexp_g && g_r >= rows_of(g_n)) {
                ++g_n;
                g_r = 0;
            }
            if (g_n >= nexp_g || g_q % NCOL == C) {
                break;
            }
            ++g_r;
            ++g_q;
        }
        if (g_n >= nexp_g || !cb_pages_reservable_at_back(xrm_cb, KSL)) {
            return false;
        }
        noc_async_read_set_trid(GTRID);
        noc_async_read(is.get_noc_addr(order[g_n] & 0xFFFF) + g_r * 32 * 4, idx_l1, 32 * 4);
        noc_async_read_set_trid(0);
        g_state = 1;
        return true;
    };
    // ---- QX: x rows to the cores of the row west of this column (the BRISC sends the rest, NOC0 east)
    uint32_t xq = C;
    auto qx = [&]() -> bool {
        if (xq >= total_rows) {
            return false;
        }
        invalidate_l1_cache();
        if (*W(scr + 8 * 16) < xq + 1) {  // XAVAIL
            return false;
        }
        if (xq >= NXR) {
            for (uint32_t t = 0; t < C; ++t) {
                if (*W(xcred + t * 16) < xq - NXR + 1) {
                    return false;
                }
            }
        }
        const uint32_t dst = xring + (xq % NXR) * KSL * xtile, fl = xflags + (xq % NXR) * 16;
        const uint32_t src = *W(scr + 9 * 16);  // XADDR
        *W(scr + 11 * 16) = xq + 1;
        for (uint32_t tc = C; tc-- > 0;) {
            noc_async_write(src, get_noc_addr(cx[tc], ry[Y], dst), KSL * xtile);
            noc_async_write(scr + 11 * 16, get_noc_addr(cx[tc], ry[Y], fl), 4);
        }
        noc_async_writes_flushed();
        *W(scr + 10 * 16) = xq + 1;  // XDONE
        xq += NCOL;
        return true;
    };
    // ---- QO: own experts' weights from DRAM into their slots
    auto entry = [&](uint32_t s, uint32_t k) { return tab + tab[1 + K + s] + 4 * k; };
    uint32_t o_s = 0, o_k[K] = {}, o_issued = 0, o_landed = 0;
    bool o_busy = false;
    auto next_own = [&]() {  // (the next slot whose next own occupant may enter: its previous occupant freed)
        invalidate_l1_cache();
        for (uint32_t t = 0; t < K; ++t) {
            const uint32_t s = (o_s + t) % K;
            while (o_k[s] < tab[1 + s] && ((entry(s, o_k[s])[0] >> 16) & 3) != 1) {
                ++o_k[s];
            }
            if (o_k[s] < tab[1 + s] && freew[s * 4] >= o_k[s]) {
                o_s = s;
                return true;
            }
        }
        return false;
    };
    auto qo = [&]() -> bool {
#ifdef STREAM_SWAP
        return false;  // (the BRISC's)
#endif
        bool did = false;
        if (!o_busy) {
            if (!next_own()) {
                return false;
            }
            o_busy = true;
            o_issued = o_landed = 0;
        }
        const uint32_t s = o_s, k = o_k[s];
        if (o_landed < o_issued) {
            const uint32_t trid = 1 + o_landed % RD;
            if (ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid)) {
                ++o_landed;
                warr[s * 4] = PK * k + o_landed;
                did = true;
            }
        }
        if (o_issued < PK && o_issued - o_landed < RD) {
            const uint32_t u = o_issued;
            const uint32_t q = entry(s, k)[3] * PKE + CH0 + u;  // (weights.slice_layout's chunk q: one DRAM bank)
            noc_async_read_set_trid(1 + u % RD);
            if constexpr (STREAM_ABL & 4096) {                   // (scratch: no weight-chunk reads, timing only)
            } else if constexpr (STREAM_ABL & (8192 | 32768)) {  // (scratch, timing only: the chunk from a bank of the
                // other half - NOC1's short response path; 32768: the bank whose NOC1 port is fewest rows south)
                const uint32_t far = get_absolute_logical_x() >= 6 ? 0 : 4, y = get_absolute_logical_y() + 2;
                const uint32_t b = (STREAM_ABL & 32768) ? (y <= 4 ? 2 : y <= 7 ? 3 : y <= 10 ? 1 : 0) : q % 4;
                noc_async_read(ws.get_noc_addr((q / 8) * CHT * 8 + (b | far)), slot_addr(s, u), CHT * wtile);
            } else if constexpr (STREAM_ABL & 1024) {  // (scratch, timing only: near half)
                const uint32_t b = (q % 4) | (get_absolute_logical_x() >= 6 ? 4 : 0);
                noc_async_read(ws.get_noc_addr((q / 8) * CHT * 8 + b), slot_addr(s, u), CHT * wtile);
            } else {
                noc_async_read(ws.get_noc_addr((q / 8) * CHT * 8 + q % 8), slot_addr(s, u), CHT * wtile);
            }
            noc_async_read_set_trid(0);
            ++o_issued;
            did = true;
        }
        if (o_landed >= PK) {
            o_busy = false;
            ++o_k[s];
            o_s = (s + 1) % K;
        }
        return did;
    };
    auto qo_done = [&]() {
#ifdef STREAM_SWAP
        return true;
#endif
        for (uint32_t s = 0; s < K; ++s) {
            if (o_k[s] < tab[1 + s]) {
                return false;
            }
        }
        return !o_busy;
    };

#ifdef STREAM_PROF
    // (WS_PROF: per queue the cycles of calls that did work / of calls that found nothing, at stamp words 64 ..)
    uint32_t pb[13] = {0}, pn[13] = {0}, pi[13] = {0}, p_iter = 0;
    auto wall = []() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    auto P = [&](uint32_t i, auto& f) -> bool {
        const uint32_t t0 = wall();
        const bool r = f();
        const uint32_t dt = wall() - t0;
        if (r) {
            pb[i] += dt;
            ++pn[i];
        } else {
            pi[i] += dt;
        }
        return r;
    };
    const uint32_t p_t0 = wall();
#else
    auto P = [](uint32_t, auto& f) -> bool { return f(); };
#endif
#ifdef STREAM_DBG
    volatile tt_l1_ptr uint32_t* dbg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(STREAM_DBG) + 128;
    uint32_t dbg_it = 0;
#endif
    while (true) {
        invalidate_l1_cache();
#ifdef STREAM_PROF
        ++p_iter;
#endif
        bool any = P(0, qw) | P(1, qf) | P(2, qr);
        any |= P(3, qb);
        any |= P(4, ql);
        any |= P(5, qp);
        any |= P(6, qh) | P(7, qz);
        any |= qm();
        any |= P(8, qy);
        any |= P(9, qx);
        any |= P(10, q1);
        any |= P(11, qa);
        any |= P(12, qo);
#ifdef STREAM_DBG
        // (WS_DBG: words 128 .. of the core's debug buffer)
        dbg[0] = ++dbg_it;
        dbg[1] = w_n;
        dbg[2] = w_dn;
        dbg[3] = freed;
        dbg[4] = b_s;
        dbg[5] = x_cred;
        dbg[6] = l_q;
        dbg[7] = l_cons;
        dbg[8] = pq;
        dbg[9] = h_q;
        dbg[10] = h_cons;
        dbg[11] = z_sent;
        dbg[12] = drained;
        dbg[13] = xq;
        dbg[14] = m_q;
        dbg[15] = a_q;
        dbg[16] = total_rows;
        dbg[17] = J;
        dbg[18] = d_n;
        dbg[19] = d_r;
        dbg[20] = y_state;
        dbg[21] = nexp_g;
        for (uint32_t s = 0; s < K && s < 8; ++s) {  // (8 words a slot from 24)
            volatile tt_l1_ptr uint32_t* e = dbg + 24 + 8 * s;
            e[0] = occ[s];
            e[1] = cur_e[s];
            e[2] = base[s];
            e[3] = live[s] | (done_c[s] << 1);
            e[4] = sent[s][0];
            e[5] = sent[s][1];
            e[6] = cur_fwd[s] | (cur_nk[s] << 4);
            e[7] = cur_dst[s][0] | (cur_dst[s][1] << 16);
        }
        dbg[96] = noc_reads_num_issued[noc_index];
        dbg[97] = noc_nonposted_writes_num_issued[noc_index];
        dbg[98] = noc_nonposted_writes_acked[noc_index];
        dbg[99] = noc_posted_writes_num_issued[noc_index];
        dbg[100] = noc_nonposted_atomics_acked[noc_index];
#endif
        if (!any && w_n >= nexp_g && w_dn >= nexp_g && freed >= nexp_g && slots_done() && b_s >= total_rows &&
            x_cred >= total_rows &&
            (!OWN || (l_q >= total_rows && l_cons >= total_rows && (SWAP || a_q >= total_rows))) && pq >= total_rows &&
            h_q >= total_rows && h_cons >= total_rows && (J != HUB || z_sent >= total_rows) && drained >= total_rows &&
            xq >= total_rows && qo_done() && (!SWAP || J != HUB || m_q >= total_rows) &&
#ifdef STREAM_SWAP
            true
#else
            g_n >= nexp_g && g_state == 0
#endif
        ) {
            break;
        }
    }
#ifdef STREAM_PROF
    {
        volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(STREAM_PROF);
        for (uint32_t i = 0; i < 13; ++i) {
            prof[64 + 2 * i] = pb[i];
            prof[65 + 2 * i] = pn[i];
            prof[96 + i] = pi[i];
        }
        prof[120] = wall() - p_t0;
        prof[121] = p_iter;
    }
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    noc_async_posted_writes_flushed();
    // the posted row writes' fence: an acknowledged 4-B write into every DRAM bank (the result buffer's spare rows from
    // STREAM_FENCE_ROW, nobody reads them) after them on the same NoC and VC; its acks mean every row landed
    for (uint32_t i = 0; i < NUM_DRAM_BANKS; ++i) {
        noc_async_write(dst_l1, os.get_noc_addr(STREAM_FENCE_ROW + i), 4);
    }
    noc_async_write_barrier();
    // (every packet forwarded by its mux before the connection closes; a mux terminates once its last client closed)
#ifndef STREAM_NOFAB
    for (uint32_t d = 0; d < 2; ++d) {
        while (mux[d].get_num_free_write_slots() != mux_nbuf) {
        }
        mux[d].close();
    }
#endif
#ifdef STREAM_SPLITW
    // the barrier behind the BRISC's NOC0 fence (stream_writer.cpp): a hub's multicasts acknowledged (its BRISC's word
    // 16) -> +1 at the barrier core's word 17, on NOC1; once every hub of the chip is in, this core's BRISC may let its
    // fence's acknowledgements cross other groups' rectangles on NOC0 (word 18)
    if (J == 0) {
        do {
            invalidate_l1_cache();
        } while (*W(scr + 16 * 16) == 0);
        noc_semaphore_inc(get_noc_addr(STREAM_BAR_X, STREAM_BAR_Y, scr + 17 * 16), 1);
        noc_async_atomic_barrier();
    }
    do {
        noc_async_read(get_noc_addr(STREAM_BAR_X, STREAM_BAR_Y, scr + 17 * 16), scr + 19 * 16, 4);
        noc_async_read_barrier();
        invalidate_l1_cache();
    } while (*W(scr + 19 * 16) < STREAM_NHUB);
    *W(scr + 18 * 16) = 1;
#endif
}
