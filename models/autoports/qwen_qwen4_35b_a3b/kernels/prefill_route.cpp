// SPDX-License-Identifier: Apache-2.0
// Prefill MoE route layout on the device (tt/prefill_route.py): the same layout tt/prefill_moe.py route_layout
// builds on the host, so the routed-expert program needs no routing readback (and a prefill can be traced).
//
// in : ids  [1, TP*K] uint32 ROW_MAJOR (one page), expert of (token t, slot k) at t*K + k.
// out: gi   [R/32, 32] uint32 ROW_MAJOR, token of each expert-grouped row (experts ascending, each expert's rows
//           from a row-tile boundary, tokens in (t, k) order; unused rows 0).
//      inv  [1, K*TP] uint32 ROW_MAJOR (one page), row of (t, k) at k*TP + t.
//      items [NC, IW] uint32 ROW_MAJOR, row c = core c's items [n, rt0, e, mt, ...]: items of <= MT row tiles of one
//           expert, assigned longest-first to the least-loaded core (cost W + ROW * mt, ties to the lower core).
// SRC = 1: ids read straight from the router top-k indices [1, 1, TP, K] uint16 TILE (K <= 16: faces 0 and 2 of each
//   row tile hold columns 0..15), not from a uint32 ROW_MAJOR copy: same values, no typecast / to_layout programs.
// One core, NCRISC only. Every token row (padding rows included) is routed: the layout depends on TP only.
#include "common.hpp"

using namespace q4;

constexpr uint32_t cb_ids = NCT("cb_ids"), cb_gi = NCT("cb_gi"), cb_inv = NCT("cb_inv"), cb_it = NCT("cb_it"),
                   cb_scr = NCT("cb_scr");
constexpr uint32_t E = NCT("e"), K = NCT("k"), TP = NCT("tp"), R = NCT("r"), NC = NCT("nc"), IW = NCT("iw"),
                   MAXI = NCT("maxi"), MT = NCT("mt"), SRC = NCT("src");
constexpr uint32_t W_COST = 10, ROW_COST = 3;

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t a_ids = get_common_arg_val<uint32_t>(0), a_gi = get_common_arg_val<uint32_t>(1),
                   a_inv = get_common_arg_val<uint32_t>(2), a_it = get_common_arg_val<uint32_t>(3);
    constexpr uint32_t N = TP * K;
    volatile tt_l1_ptr uint32_t* ids32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ids));
    volatile tt_l1_ptr uint16_t* ids16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_ids));
    // id of (t, k): SRC 0 at t*K + k; SRC 1 in the compacted faces (tile t/32: face 0 then face 2, 16 x 16 each)
    auto id_at = [&](uint32_t t, uint32_t k) -> uint32_t {
        if constexpr (SRC == 0) {
            return ids32[t * K + k];
        } else {
            const uint32_t r = t & 31;
            return ids16[(t >> 5) * 512 + (r >> 4) * 256 + (r & 15) * 16 + k];
        }
    };
    volatile tt_l1_ptr uint32_t* gi = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_gi));
    volatile tt_l1_ptr uint32_t* inv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_inv));
    volatile tt_l1_ptr uint32_t* it = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_it));
    volatile tt_l1_ptr uint32_t* scr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scr));
    // per-expert counters and core loads in the RISC's local data memory (not L1): the loops below touch them once
    // per routed row
    static uint32_t cnt[E], cur[E], load[NC];
    volatile tt_l1_ptr uint32_t* list = scr + 2 * E + NC;  // items (rt0, e, mt), R/32 at most

    if constexpr (SRC == 0) {
        const InterleavedAddrGen<true> g{.bank_base_address = a_ids, .page_size = N * 4};
        noc_async_read(get_noc_addr(0, g), get_write_ptr(cb_ids), N * 4);
        noc_async_read_barrier();
    } else {
        const InterleavedAddrGen<true> g{.bank_base_address = a_ids, .page_size = 2048};
        for (uint32_t rt = 0; rt < TP / 32; rt++) {
            const uint64_t a = get_noc_addr(rt, g);
            noc_async_read(a, get_write_ptr(cb_ids) + rt * 1024, 512);               // face 0: rows 0..15
            noc_async_read(a + 1024, get_write_ptr(cb_ids) + rt * 1024 + 512, 512);  // face 2: rows 16..31
        }
        noc_async_read_barrier();
    }
    for (uint32_t e = 0; e < E; e++) {
        cnt[e] = 0;
    }
    for (uint32_t t = 0; t < TP; t++) {
        for (uint32_t k = 0; k < K; k++) {
            cnt[id_at(t, k)] += 1;
        }
    }
    uint32_t nitems = 0;
    {
        uint32_t r = 0;
        for (uint32_t e = 0; e < E; e++) {
            cur[e] = r;
            const uint32_t nt = (cnt[e] + 31) / 32;
            for (uint32_t a = 0; a < nt; a += MT) {
                list[3 * nitems] = r / 32 + a;
                list[3 * nitems + 1] = e;
                list[3 * nitems + 2] = (nt - a) < MT ? (nt - a) : MT;
                nitems++;
            }
            r += nt * 32;
        }
    }
    for (uint32_t r = 0; r < R; r++) {
        gi[r] = 0;
    }
    for (uint32_t t = 0; t < TP; t++) {
        for (uint32_t k = 0; k < K; k++) {
            const uint32_t e = id_at(t, k);
            const uint32_t r = cur[e];
            cur[e] = r + 1;
            gi[r] = t;
            inv[k * TP + t] = r;
        }
    }
    // longest first (stable by mt descending), each to the least-loaded core
    for (uint32_t c = 0; c < NC; c++) {
        load[c] = 0;
        it[c * IW] = 0;
    }
    for (uint32_t m = MT; m >= 1; m--) {
        for (uint32_t j = 0; j < nitems; j++) {
            if (list[3 * j + 2] != m) {
                continue;
            }
            uint32_t best = 0;
            for (uint32_t c = 1; c < NC; c++) {
                if (load[c] < load[best]) {
                    best = c;
                }
            }
            load[best] += W_COST + ROW_COST * m;
            volatile tt_l1_ptr uint32_t* row = it + best * IW;
            const uint32_t n = row[0];
            if (n < MAXI) {  // cannot happen for the row counts tt/prefill_route.py allows (checked there)
                row[1 + 3 * n] = list[3 * j];
                row[2 + 3 * n] = list[3 * j + 1];
                row[3 + 3 * n] = m;
                row[0] = n + 1;
            }
        }
    }
    {
        const InterleavedAddrGen<true> g{.bank_base_address = a_gi, .page_size = 128};
        for (uint32_t p = 0; p < R / 32; p++) {
            noc_async_write(get_write_ptr(cb_gi) + p * 128, get_noc_addr(p, g), 128);
        }
        const InterleavedAddrGen<true> gv{.bank_base_address = a_inv, .page_size = N * 4};
        noc_async_write(get_write_ptr(cb_inv), get_noc_addr(0, gv), N * 4);
        const InterleavedAddrGen<true> gt{.bank_base_address = a_it, .page_size = IW * 4};
        for (uint32_t c = 0; c < NC; c++) {
            noc_async_write(get_write_ptr(cb_it) + c * IW * 4, get_noc_addr(c, gt), IW * 4);
        }
        noc_async_write_barrier();
    }
#endif
}
