// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The expert stream, full K (stream.py with GroupConfig.fk): a group core's NCRISC, NOC1 - the fabric, the result rows,
// and on the hub (core 24, the rectangle's NOC1 multicast start corner) the group's multicasts; the BRISC
// (fk_writer.cpp) takes every DRAM read and every send to the hub on NOC0. Core (C, Y) of a 5 x 5 group, J = 5 C + Y;
// lane g. Loads the counts and the lane's slot table, connects to the lane's muxes, then a non-blocking loop over:
//   weights (as stream_reader.cpp): QF forwards, QW the compute's weight CBs (gate/up CB 1 - owners only - and down
//     CB 3), QR a done and forwarded occupant frees its slot (the BRISC reads the chip's own experts).
//   QB (owners): each x ring row into CB 0 as the hub's multicast flag arrives (XFLAGS word q % NXR).
//   QH: each h ring row into CB 2 as the hub's multicast flag arrives (HCOLF word 5 (q % NS)).
//   QY: each row of a down row tile (CB 17, pack-untilized) to its result row at this core's down columns, posted;
//     fenced at the end (STREAM_FENCE_ROW).
//   the hub - the group's only multicaster, one linked chain at a time, each started once the previous one is
//   acknowledged (BH-85: kernels/mclink.hpp), every tree inside the group's rectangle:
//     QM: h row q, once its 20 tiles are in slot q % NS of the hub's h ring (HFLAGS) and all 25 cores consumed the
//         slot's previous row (HCNT, atomic increments), to the same slot of the 25 cores, then its flag (HCOLF).
//     QX: x row q, once its 5 blocks are in slot q % NXR of the hub's x ring (XFUN) and the 20 owners consumed the
//         slot's previous row (XCNT), to the same slot of the owners (rows 0-3), then its flag (XFLAGS).
//     QC: once x row q's multicast has left, row q + NXR's 5 tilizers (column (q + NXR) % 5) may fill its slot (XC0).
//     QZ: h rows freed = min(multicast, consumed here) -> HCRED of the 20 owners.
// Arguments: kernel_args.FK_READER_CT / FK_READER_RT (FK_FEED: FK_READER_FEED_RT, the same with RTF_ names).
//   CT: DCOLS, OWN, NXR, XRING (x ring), XFLAGS, XFUN, XTILE (x tile bytes), SCRATCH (scratch words), KTD, NS,
//     HRING (h ring), HFLAGS, HCOLF, HCRED, HCNT, HTILE (h tile bytes), K (slots), WRING (weight slots), WARR, CRED,
//     FREEW, CHT, WTILE (weight tile bytes), PKE, COUNTS (counts, L1), TABLE (slot table, L1), TB (table page bytes),
//     RMAX, LISTS (lists, L1), NEXP, HT, MUX_NBUF (mux buffers a channel), BK, XB, WGU, XCNT, XC0, then from
//     CT_ACCESSORS the TensorAccessorArgs of the result buffer, the counts, the tables, the destination lists.
//   RT: J, G (g), NEXP_G (the lane's experts), OUT (result buffer), DS (first down column), MESH (mesh id),
//     NEIGHBOUR0 / NEIGHBOUR1 the direction-d neighbour (as stream_reader.cpp), COLS (5) the group's NoC columns,
//     ROWS (5) its NoC rows, COUNTS, TABLES, DEST (destination lists), then from RT_MUX the fabric mux V2 client args
//     of direction 0 and 1 (12 words each). FK_FEED: RTF_FEEDER the feeder's NoC x | y << 8, the mux args from RTF_MUX.
// Scratch words (16 B apart): 0 x flag, 2 h flag (the hub's).
#include "api/dataflow/dataflow_api.h"
#include "mclink.hpp"

#ifndef STREAM_NOFAB
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_v2_sender.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/mesh/api.h"
using namespace tt::tt_fabric::mesh::experimental;
#endif

constexpr uint32_t xr_cb = tt::CBIndex::c_0;
constexpr uint32_t w_cb = tt::CBIndex::c_1;
constexpr uint32_t hr_cb = tt::CBIndex::c_2;
constexpr uint32_t wd_cb = tt::CBIndex::c_3;
constexpr uint32_t y_cb = tt::CBIndex::c_17;

void kernel_main() {
    constexpr uint32_t DCOLS = get_compile_time_arg_val(CT_DCOLS);
    constexpr bool OWN = get_compile_time_arg_val(CT_OWN) != 0;
    constexpr uint32_t NXR = get_compile_time_arg_val(CT_NXR), xring = get_compile_time_arg_val(CT_XRING);
    constexpr uint32_t xflags = get_compile_time_arg_val(CT_XFLAGS), xfun = get_compile_time_arg_val(CT_XFUN);
    constexpr uint32_t xtile = get_compile_time_arg_val(CT_XTILE), scr = get_compile_time_arg_val(CT_SCRATCH);
    constexpr uint32_t KTD = get_compile_time_arg_val(CT_KTD), NS = get_compile_time_arg_val(CT_NS);
    constexpr uint32_t hring = get_compile_time_arg_val(CT_HRING), hflags = get_compile_time_arg_val(CT_HFLAGS);
    constexpr uint32_t hcolf = get_compile_time_arg_val(CT_HCOLF), hcred = get_compile_time_arg_val(CT_HCRED);
    constexpr uint32_t hcnt = get_compile_time_arg_val(CT_HCNT), htile = get_compile_time_arg_val(CT_HTILE);
    constexpr uint32_t K = get_compile_time_arg_val(CT_K), wring = get_compile_time_arg_val(CT_WRING);
    constexpr uint32_t warr_addr = get_compile_time_arg_val(CT_WARR), cred_addr = get_compile_time_arg_val(CT_CRED);
    constexpr uint32_t freew_addr = get_compile_time_arg_val(CT_FREEW), CHT = get_compile_time_arg_val(CT_CHT);
    constexpr uint32_t wtile = get_compile_time_arg_val(CT_WTILE), PKE = get_compile_time_arg_val(CT_PKE);
    constexpr uint32_t counts_l1 = get_compile_time_arg_val(CT_COUNTS), table_l1 = get_compile_time_arg_val(CT_TABLE);
    constexpr uint32_t TB = get_compile_time_arg_val(CT_TB), RMAX = get_compile_time_arg_val(CT_RMAX);
    constexpr uint32_t idx_l1 = get_compile_time_arg_val(CT_LISTS), NEXP = get_compile_time_arg_val(CT_NEXP);
    constexpr uint32_t HT = get_compile_time_arg_val(CT_HT);
    constexpr uint8_t mux_nbuf = get_compile_time_arg_val(CT_MUX_NBUF);
    constexpr uint32_t BK = get_compile_time_arg_val(CT_BK), XB = get_compile_time_arg_val(CT_XB);
    constexpr uint32_t WGU = get_compile_time_arg_val(CT_WGU);
    constexpr uint32_t xcnt = get_compile_time_arg_val(CT_XCNT), xc0 = get_compile_time_arg_val(CT_XC0);
    constexpr auto oargs = TensorAccessorArgs<CT_ACCESSORS>();
    constexpr auto cargs = TensorAccessorArgs<oargs.next_compile_time_args_offset()>();
    constexpr auto targs = TensorAccessorArgs<cargs.next_compile_time_args_offset()>();
    constexpr auto dargs = TensorAccessorArgs<targs.next_compile_time_args_offset()>();
    constexpr uint32_t NR = 5, NCOL = 5, NOWN = 4, NH = NOWN * NCOL, GC = NR * NCOL, HUB = GC - 1;
    constexpr uint32_t WDN = KTD * DCOLS;  // a slice's down tiles
    constexpr uint32_t GU_PK = WGU / CHT, PK = (WGU + WDN) / CHT;
    constexpr uint32_t XRT = XB * BK, ROWB = XRT * xtile;  // an x row's tiles, bytes
    static_assert(WGU % CHT == 0 && WDN % CHT == 0);
    static_assert(K <= 7);
    constexpr bool WT = PK > 0;  // (the x hub, core 24, holds no weights, runs no downs, consumes no h rows)
    constexpr uint32_t Y_TRID = 0xD;

    const uint32_t J = get_arg_val<uint32_t>(RT_J), g = get_arg_val<uint32_t>(RT_G),
                   nexp_g = get_arg_val<uint32_t>(RT_NEXP_G);
    const uint32_t DS = get_arg_val<uint32_t>(RT_DS);
    const uint16_t my_mesh = get_arg_val<uint32_t>(RT_MESH);
    const uint8_t nchip[2] = {
        (uint8_t)get_arg_val<uint32_t>(RT_NEIGHBOUR0), (uint8_t)get_arg_val<uint32_t>(RT_NEIGHBOUR1)};
    const uint32_t nbx[2] = {
        (get_arg_val<uint32_t>(RT_NEIGHBOUR0) >> 8) & 0xFF, (get_arg_val<uint32_t>(RT_NEIGHBOUR1) >> 8) & 0xFF};
    const uint32_t nby[2] = {get_arg_val<uint32_t>(RT_NEIGHBOUR0) >> 16, get_arg_val<uint32_t>(RT_NEIGHBOUR1) >> 16};
    uint32_t cx[NCOL], ry[NR];
    for (uint32_t i = 0; i < NCOL; ++i) {
        cx[i] = get_arg_val<uint32_t>(RT_COLS + i);
    }
    for (uint32_t i = 0; i < NR; ++i) {
        ry[i] = get_arg_val<uint32_t>(RT_ROWS + i);
    }
    const uint32_t C = J / NR, Y = J % NR;
    const auto os = TensorAccessor(oargs, get_arg_val<uint32_t>(RT_OUT), HT * 64);
    // STREAM_OSIDE (StreamConfig.oside, EP-4's O layout): result row d at page (d >> 2) 8 + 4 side + (d & 3), with 2 at
    // (d / 3) 8 + 4 side + 1 + d % 3 (three banks a side); side 1 on the chip's east half (logical x >= STREAM_EAST_X:
    // config.DRAM_EAST_X), whose DRAM column is next to it
#if defined(STREAM_OSIDE)
    const uint32_t oside4 =
        (get_absolute_logical_x() >= STREAM_EAST_X) != (STREAM_OSIDE == 3) ? 4 : 0;  // (3: sides swapped)
#if STREAM_OSIDE == 2
    auto orow = [oside4](uint32_t d) { return (d / 3) * 8 + oside4 + 1 + d % 3; };
#else
    auto orow = [oside4](uint32_t d) { return (d >> 2) * 8 + oside4 + (d & 3); };
#endif
#else
    auto orow = [](uint32_t d) { return d; };
#endif
    const auto cs = TensorAccessor(cargs, get_arg_val<uint32_t>(RT_COUNTS), NEXP * 4);
    const auto ts = TensorAccessor(targs, get_arg_val<uint32_t>(RT_TABLES), TB);
    const auto dls = TensorAccessor(dargs, get_arg_val<uint32_t>(RT_DEST), RMAX * 32 * 4);
#ifdef FK_FEED
    constexpr uint32_t MUX_RT =
        RTF_MUX;                     // (the mux client args: 12 a direction; RTF_FEEDER the feeder's NoC x | y << 8)
    constexpr uint32_t XA = FK_XA;   // (the x hub's blocks of a row: 0 .. XA - 1; the feeder's the rest)
#else
    constexpr uint32_t MUX_RT = RT_MUX;  // (the mux client args: 12 a direction)
    constexpr uint32_t XA = XB;
#endif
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
    bool live[K];
    bool done_c[K] = {};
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

    // ---- QW: the compute's weight CBs (row 4 has no gate/up: WGU 0)
    uint32_t w_n = 0, w_dn = 0, freed = 0, gu_pages = 0, dn_pages = 0;
    const uintptr_t dn_ack = (uintptr_t)get_cb_tiles_acked_ptr(wd_cb);
    uintptr_t gu_ack = 0;
    uint16_t gu_last = 0, dn_last = (uint16_t)reg_read(dn_ack);
    if constexpr (WGU > 0) {
        gu_ack = (uintptr_t)get_cb_tiles_acked_ptr(w_cb);
        gu_last = (uint16_t)reg_read(gu_ack);
    }
    auto qw = [&]() -> bool {
        if constexpr (!WT) {
            return false;
        }
        bool did = false;
        if (w_n < nexp_g) {
            const uint32_t o = order[w_n], s = (o >> 16) & 0xFF;
            if constexpr (WGU > 0) {
                if (cur_e[s] == (o & 0xFFFF) && warr[s * 4] >= base[s] + GU_PK &&
                    cb_pages_reservable_at_back(w_cb, WGU)) {
                    cb_reserve_back(w_cb, WGU);
                    cb_push_back(w_cb, WGU);
                    ++w_n;
                    did = true;
                }
            } else {
                ++w_n;  // (nothing to push: the down weights follow)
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
        const uint16_t b = (uint16_t)reg_read(dn_ack);
        dn_pages += (uint16_t)(b - dn_last);
        dn_last = b;
        uint32_t f = dn_pages / (WDN ? WDN : 1);  // (WDN 0: the x hub, never reached)
        if constexpr (WGU > 0) {
            const uint16_t a = (uint16_t)reg_read(gu_ack);
            gu_pages += (uint16_t)(a - gu_last);
            gu_last = a;
            if (gu_pages / WGU < f) {
                f = gu_pages / WGU;
            }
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
    auto& forward = qf;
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

    // ---- QB (owners): x ring rows into CB 0 as the hub's multicast flag arrives
    uint32_t b_s = 0;
    auto qb = [&]() -> bool {
        if constexpr (!OWN) {
            return false;
        }
        if (b_s >= total_rows || !cb_pages_reservable_at_back(xr_cb, XRT)) {
            return false;
        }
        invalidate_l1_cache();
        if (*W(xflags + (b_s % NXR) * 16) < b_s + 1) {
            return false;
        }
#ifdef FK_FEED
        if (*W(FK_XFLAGS2 + (b_s % NXR) * 16) < b_s + 1) {  // (the feeder's blocks)
            return false;
        }
#endif
        cb_reserve_back(xr_cb, XRT);
        cb_push_back(xr_cb, XRT);

        ++b_s;
        return true;
    };

    // ---- QA (owners): h tile of row q -> slot q % NS of the h hub's (core 0) ring at index 4 C + Y, then its flag,
    // once the hub freed row q - NS (HCRED)
    uint32_t a_q = 0;
    bool a_out = false;
#ifdef FK_FEED
    const uint32_t hidx = 4 * C + Y, h0x = get_arg_val<uint32_t>(RTF_FEEDER) & 0xFF,
                   h0y = get_arg_val<uint32_t>(RTF_FEEDER) >> 8;
#else
    const uint32_t hidx = 4 * C + Y, h0x = cx[0], h0y = ry[0];
#endif
    auto qa = [&]() -> bool {
        if constexpr (!OWN) {
            return false;
        }
        if (a_out) {
            if (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
                return false;
            }
            cb_pop_front(tt::CBIndex::c_16, 1);
            ++a_q;
            a_out = false;
            return true;
        }
        if (a_q >= total_rows || !cb_pages_available_at_front(tt::CBIndex::c_16, 1)) {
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
        noc_async_write(
            get_read_ptr(tt::CBIndex::c_16), get_noc_addr(h0x, h0y, hring + (s * KTD + hidx) * htile), htile);
        noc_async_write(scr + 6 * 16, get_noc_addr(h0x, h0y, hflags + (s * NH + hidx) * 16), 4);

        a_out = true;
        return true;
    };

    // ---- QH: h ring rows into CB 2 as the h hub's multicast flag arrives; each row consumed counted at the hub
    // (an atomic increment of HCNT word q % NS; the hub's own count also to scratch word 12 for its BRISC)
    uint32_t h_q = 0, h_pages = 0, h_cons = 0;
    const uintptr_t hacked = (uintptr_t)get_cb_tiles_acked_ptr(hr_cb);
    uint16_t h_last = (uint16_t)reg_read(hacked);
    auto qh = [&]() -> bool {
        if constexpr (!WT) {
            return false;
        }
        bool did = false;
        if (h_q < total_rows && cb_pages_reservable_at_back(hr_cb, KTD)) {
            invalidate_l1_cache();
            if (*W(hcolf + (h_q % NS) * NCOL * 16) >= h_q + 1) {
                cb_reserve_back(hr_cb, KTD);
                cb_push_back(hr_cb, KTD);

                ++h_q;
                did = true;
            }
        }
        const uint16_t a = (uint16_t)reg_read(hacked);
        h_pages += (uint16_t)(a - h_last);
        h_last = a;
        while (h_pages / KTD > h_cons) {
            noc_semaphore_inc(get_noc_addr(h0x, h0y, hcnt + (h_cons % NS) * 16), 1);
            ++h_cons;
            if (J == 0) {
                *W(scr + 12 * 16) = h_cons;
            }
            did = true;
        }
        return did;
    };

    // ---- QY: each row of a down row tile to its result row, at this core's columns (0: next row tile, 1: its 32
    // destinations requested, 2: its rows written); posted, CB 17's pages freed once the writes have left
    constexpr uint32_t seg = DCOLS * 64;  // a row's bytes at this core's columns
    constexpr uint32_t dst_l1 = idx_l1 + 256;
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_l1);
    uint32_t drained = 0, d_n = 0, d_r = 0, y_state = 0, y_r = 0, y_nr = 0;
    auto qy = [&]() -> bool {
        if constexpr (DCOLS == 0) {
            return false;
        }
        if (y_state == 2) {
            if (!ncrisc_noc_posted_writes_sent(noc_index)) {
                return false;
            }
            cb_pop_front(y_cb, DCOLS);

            ++d_r;
            ++drained;
            y_state = 0;
            return true;
        }
        if (y_state == 1) {
            if (y_r == 0) {
                if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, Y_TRID)) {
                    return false;
                }
                invalidate_l1_cache();
                if (!cb_pages_available_at_front(y_cb, DCOLS)) {
                    return false;
                }
                const uint32_t m = counts[16 + (order[d_n] & 0xFFFF)] - d_r * 32;
                y_nr = m < 32 ? m : 32;
            }
            uint32_t l1 = get_read_ptr(y_cb) + y_r * seg;
            bool did = false;
            for (; y_r < y_nr; ++y_r, l1 += seg) {
                // (FK_QYNB: leave the pass when the write command buffer is still busy instead of waiting on it)
                if (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
                    return did;
                }
                noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(l1, os.get_noc_addr(orow(dst[y_r]), DS * 64), seg);
                did = true;
            }
            y_r = 0;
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
        noc_async_read_set_trid(Y_TRID);
        noc_async_read(dls.get_noc_addr(order[d_n] & 0xFFFF) + d_r * 128, dst_l1, 128);
        noc_async_read_set_trid(0);
        y_state = 1;
        return true;
    };

    // ---- the hub's multicasts (NOC1, from the rectangle's start corner) and credits
    McastGate mgate;
    const uint64_t owners = get_noc_multicast_addr(cx[NCOL - 1], ry[NOWN - 1], cx[0], ry[0], 0);
    uint32_t m_x = 0, x_sent = 0, x_seen = 0xFFFFFFFF;
    bool x_out = false;
    auto qx = [&]() -> bool {
        if (J != HUB) {
            return false;
        }
        if (x_out) {
            if (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
                return false;
            }
#ifdef FK_HUB_X
            // The previous multicast no longer reads this slot.
            cb_pop_front(tt::CBIndex::c_8, XA * BK);
#endif
            x_sent = ++m_x;
            x_out = false;
            return true;
        }
        if (m_x >= total_rows || !mgate.ready(noc_index)) {
            return false;
        }
        const uint32_t s = m_x % NXR;
        invalidate_l1_cache();
#ifdef FK_HUB_X
        if (!cb_pages_available_at_front(tt::CBIndex::c_8, XA * BK)) {
            return false;
        }
#else
        for (uint32_t kb = 0; kb < XA; ++kb) {
            if (*W(xfun + (s * XB + kb) * 16) < m_x + 1) {
                return false;
            }
        }
#endif
        if (x_seen != m_x) {
            // (row stamps: the row's 5 blocks in, first seen)
            x_seen = m_x;
        }
        if (*W(xcnt + s * 16) < NH * (m_x / NXR)) {
            return false;
        }

        *W(scr) = m_x + 1;
        const uint32_t slot = xring + s * ROWB;
        noc_async_writes_flushed();
#ifdef FK_HUB_X
        noc_async_write_multicast(get_read_ptr(tt::CBIndex::c_8), owners | slot, XA * BK * xtile, NH, WS_MC_LINKED);
#else
        noc_async_write_multicast(slot, owners | slot, XA * BK * xtile, NH, WS_MC_LINKED);
#endif
        noc_async_write_multicast(scr, owners | (xflags + s * 16), 4, NH, false);
        mgate.issued(noc_index);

        x_out = true;
        return true;
    };
    uint32_t c_sent = 0;
    auto qc = [&]() -> bool {
        if (J != HUB || c_sent >= x_sent) {
            return false;
        }
#ifdef FK_HUB_X
        c_sent = x_sent;  // CB 8 backpressure replaces the remote tilizer credit loop.
#endif
        while (c_sent < x_sent) {
            const uint32_t q = c_sent + NXR;
            if (q < total_rows) {  // (row q's tilizers: the cores (q % 5, kb))
                for (uint32_t kb = 0; kb < XA; ++kb) {
                    noc_inline_dw_write(get_noc_addr(cx[kb], ry[NR - 1], xc0), c_sent + 1);  // (row 4's tilizers)
                }
            }
            ++c_sent;
        }
        return true;
    };
#define PQ(i, f) f()
    while (true) {
        invalidate_l1_cache();
        bool any = PQ(7, qx);
        any |= PQ(8, qc);
        any |= PQ(4, qa);
        any |= PQ(0, qw) | PQ(1, forward) | PQ(2, qr);
        any |= PQ(3, qb);
        any |= PQ(5, qh);
        any |= PQ(6, qy);
        if (!any && (!WT || (w_n >= nexp_g && w_dn >= nexp_g && freed >= nexp_g && slots_done())) &&
            (!OWN || (b_s >= total_rows && a_q >= total_rows && !a_out)) &&
            (!WT || (h_q >= total_rows && h_cons >= total_rows && drained >= total_rows)) &&
            (J != HUB || (m_x >= total_rows && !x_out && c_sent >= total_rows))) {
            break;
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    noc_async_posted_writes_flushed();
    // the posted row writes' fence: an acknowledged 4-B write into every DRAM bank (the result buffer's spare rows from
    // STREAM_FENCE_ROW, nobody reads them) after them on the same NoC and VC; its acks mean every row landed
    for (uint32_t i = 0; i < NUM_DRAM_BANKS; ++i) {
        noc_async_write(dst_l1, os.get_noc_addr(STREAM_FENCE_ROW + i), 4);
    }
    noc_async_write_barrier();
#ifndef STREAM_NOFAB
    for (uint32_t d = 0; d < 2; ++d) {
        while (mux[d].get_num_free_write_slots() != mux_nbuf) {
        }
        mux[d].close();
    }
#endif
}
