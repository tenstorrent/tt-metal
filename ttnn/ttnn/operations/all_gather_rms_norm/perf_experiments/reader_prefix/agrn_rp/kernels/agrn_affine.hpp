// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm — the gamma / beta slice load (worker WRITER; included by the reader for the legacy path).
// cb_gamma / cb_beta page j = local tile-column w_start + j: row 0 of face 0 at +0, row 0 of face 1 at
// +g_face_bytes (compute reads them ROW-broadcast; rows 1..15 are don't-care). Global column of local column lc is
// p * W_local + lc.
//   direct (TILE weight, tile-aligned W_local, 64 B-aligned pages): page j's rows 0 are rows 0 of ONE source tile
//     (s0 + j), at the same offsets -> ONE DRAM read per page of [face 0 | face 1 row 0] (g_face_bytes + 16 datums)
//     straight into the cb page (DRAM reads need src / dst congruent mod 64: both at a page base).
//   otherwise: the source rows (a stick, or row 0 of faces 0 / 1 of a TILE weight tile) land in a 64 B-aligned
//     scratch with a 128 B row stride, then an element-wise copy builds the pages (any W_local offset).
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "agrn_worker_args.hpp"

namespace agrn {

constexpr bool affine_direct_ct = gamma_is_tile && (W_local % TILE == 0);

template <uint32_t cb>
inline bool affine_direct() {
    if constexpr (!affine_direct_ct) {
        return false;
    } else {
        return ((get_write_ptr(cb) | gamma_page_bytes) & 63u) == 0;
    }
}

// Issue the slice's DRAM reads (no barrier). Direct: reserves the cb pages and reads into them.
template <uint32_t cb, typename Acc>
inline void affine_issue(const Acc& acc, uint32_t p, const WorkerId& w, uint32_t scratch, bool direct) {
    constexpr uint32_t eb = gamma_elem_bytes;
    constexpr uint32_t g_face_bytes = FACE * FACE * eb;
    if (direct) {
        cb_reserve_back(cb, w.cw);
        const uint32_t base = get_write_ptr(cb);
        const uint32_t s0 = (p * W_local) / TILE + w.w_start;
        for (uint32_t j = 0; j < w.cw; ++j) {
            noc_async_read(acc.get_noc_addr(s0 + j), base + j * gamma_page_bytes, g_face_bytes + FACE * eb);
        }
        return;
    }
    const uint32_t c0 = p * W_local + w.w_start * TILE;
    const uint32_t lc_end = ((w.w_start + w.cw) * TILE) < W_local ? (w.w_start + w.cw) * TILE : W_local;
    const uint32_t c_end = p * W_local + lc_end;  // exclusive
    const uint32_t s0 = c0 / TILE;
    const uint32_t s1 = (c_end - 1) / TILE;
    for (uint32_t s = s0; s <= s1; ++s) {
        const uint32_t row = scratch + (s - s0) * 128;
        if constexpr (gamma_is_tile) {
            noc_async_read(acc.get_noc_addr(s, 0), row, FACE * eb);
            noc_async_read(acc.get_noc_addr(s, g_face_bytes), row + 64, FACE * eb);
        } else {
            noc_async_read(acc.get_noc_addr(s, 0), row, TILE * eb);
        }
    }
}

// After the read barrier: push the direct pages, or build them from the scratch rows and push.
template <uint32_t cb>
inline void affine_finish(uint32_t p, const WorkerId& w, uint32_t scratch, bool direct) {
    if (direct) {
        cb_push_back(cb, w.cw);
        return;
    }
    constexpr uint32_t eb = gamma_elem_bytes;
    constexpr uint32_t g_face_bytes = FACE * FACE * eb;
    const uint32_t s0 = (p * W_local + w.w_start * TILE) / TILE;
    cb_reserve_back(cb, w.cw);
    const uint32_t base = get_write_ptr(cb);
    for (uint32_t j = 0; j < w.cw; ++j) {
        const uint32_t page = base + j * gamma_page_bytes;
        for (uint32_t e = 0; e < TILE; ++e) {
            const uint32_t lc = (w.w_start + j) * TILE + e;
            const uint32_t dst = page + (e < FACE ? e * eb : g_face_bytes + (e - FACE) * eb);
            uint32_t src = 0;
            if (lc < W_local) {
                const uint32_t c = p * W_local + lc;
                const uint32_t ee = c % TILE;
                const uint32_t row = scratch + (c / TILE - s0) * 128;
                if constexpr (gamma_is_tile) {
                    src = row + (ee < FACE ? ee * eb : 64 + (ee - FACE) * eb);
                } else {
                    src = row + ee * eb;
                }
            }
            if constexpr (eb == 4) {
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst) =
                    src ? *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src) : 0u;
            } else {
                *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst) =
                    src ? *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src) : static_cast<uint16_t>(0);
            }
        }
    }
    cb_push_back(cb, w.cw);
}

}  // namespace agrn
