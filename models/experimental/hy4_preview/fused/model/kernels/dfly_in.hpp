// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The ROOT's part of the two IN programs of a DFly2 pass WITH a draft section (kernels/embed_hub.cpp HY4_IN_WALK == 3
// and == 4; fused/model/walk.py ``dfly_in_walk`` / ``dfly_in_feed`` word for word; spec hy4_specs/dfly2_device_spec.md
// 3.6 "Kinds on the root, between the two IN programs"). Plain word arithmetic on arrays of uint32 that the kernel
// holds in its scratch (L1); no NoC call, so the host compiles this header as it is (model/tests/host_dfly_in.cpp,
// compared with the host functions by model/tests/test_dfly_in_host.py).
//
//   walk3 (form 3, D-in): ``dfly_walk`` of form 2 (HY4_IN_WALK == 2) on the same pages, plus each row's START (the
//     first position of its block: position - index of its wiring word; IDLE for an idle row). Outputs:
//       bcast[32]  what goes to every chip (128 B): the table ids (a TOKEN row its token, a DRAFT row the mask id,
//                  an idle row 0; a token outside the table 0) | positions | src | start
//       fed[16]    the FED page and the walk page's words 0 .. 15: a TOKEN row's token, DRAFT (bit 30) on a DRAFT
//                  row, 0 on an idle one | positions
//       src16[16]  SOURCES (the read pack's slot 2): src of the 8 rows, NONE in words 8 .. 15
//     Returns 1 when the forced page is to be cleared behind the pass (a host row was taken and the page is not
//     sticky), else 0.
//   feed4 (form 4, the verify's IN behind the draft section): FED as form 3 left it -> the 16 words the rows run: a
//     word with bit 30 becomes the DRAFT page's word r; an id outside the table 0; the positions as they are.
//   prev5 (form 5, the gathers of a correction step of the draft section, WP7; walk.py ``dfly_prev``): the PREV
//     wiring of spec 3.4 ("Steps over all rows at once"): row r's prev is the token row r - 1 runs, as feed4 completes
//     it from FED and the DRAFT page as the step before left it (a TOKEN row's token, a DRAFT row's draft); row 0: 0
//     (its step output is never fed); an id outside the table 0. Words 8 .. 15: 0 (no positions: the 64-B broadcast of
//     table ids only).
//
// The inputs are read in full before any output word is written, and no output aliases an input.

#pragma once

#include <cstdint>

namespace hy4w {

constexpr uint32_t ROWS = 8;
constexpr uint32_t IDLE = 0xFFFFFFFFu;
constexpr uint32_t IDLE_FROM = 1u << 27;
constexpr uint32_t NONE = 0xFFFFFFFFu;
constexpr uint32_t FORCED = 1u << 31;
constexpr uint32_t DRAFT = 1u << 30;
constexpr uint32_t TOKEN_BITS = DRAFT - 1u;
constexpr uint32_t STICKY = 8;  // the forced page's word that keeps the page behind the pass

// ids: HEAD's ids of the pass before (8 words); forced: the forced page (9 words: 8 rows, STICKY); hsrc: the host's
// source page (8 words); page: the walk page (32 words: fed | positions | wiring | last).
inline uint32_t walk3(
    const volatile uint32_t* ids,
    const volatile uint32_t* forced,
    const volatile uint32_t* hsrc,
    const volatile uint32_t* page,
    uint32_t vocab,
    uint32_t mask,
    volatile uint32_t* bcast,
    volatile uint32_t* fed,
    volatile uint32_t* src16) {
    const volatile uint32_t* ran = page;  // the tokens the rows ran in the pass before
    const volatile uint32_t* pos = page + 8;
    const volatile uint32_t* wiring = page + 16;
    const volatile uint32_t* last = page + 24;
    uint32_t any_host = 0;
    for (uint32_t r = 0; r < ROWS; ++r) {
        uint32_t token = 0;
        uint32_t position = IDLE;
        uint32_t source = NONE;
        uint32_t start = IDLE;
        uint32_t draft = 0;
        const uint32_t force = forced[r];
        if (force >> 30) {  // FORCED (bit 31) or DRAFT (bit 30): the host's row
            any_host = 1;
            source = hsrc[r];
            if (pos[r] < IDLE_FROM) {
                position = pos[r];
                start = position - ((wiring[r] >> 8) & 0xFFu);
                if (force >> 31) {
                    token = force & TOKEN_BITS;
                } else {
                    draft = 1;
                }
            }
        } else {
            const uint32_t first = wiring[r] & 0xFFu;
            const uint32_t index = (wiring[r] >> 8) & 0xFFu;
            const uint32_t width = (wiring[r] >> 16) & 0xFFu;
            if (width != 0 && first + width <= ROWS && pos[first] < IDLE_FROM) {
                uint32_t a = 0;
                while (a + 1 < width && pos[first + a + 1] < IDLE_FROM && ran[first + a + 1] == ids[first + a]) {
                    ++a;
                }
                const uint32_t q = pos[first] + a + 1 + index;
                if (q <= last[first]) {
                    position = q;
                    start = q - index;
                    source = first + a;
                    if (index == 0) {
                        token = ids[first + a];
                    } else {
                        draft = 1;
                    }
                }
            }
        }
        if (token >= vocab) {
            token = 0;
        }
        bcast[r] = draft ? mask : token;
        bcast[ROWS + r] = position;
        bcast[2 * ROWS + r] = source;
        bcast[3 * ROWS + r] = start;
        fed[r] = draft ? DRAFT : token;
        fed[ROWS + r] = position;
        src16[r] = source;
        src16[ROWS + r] = NONE;
    }
    return (any_host != 0 && forced[STICKY] == 0) ? 1u : 0u;
}

// fed: the FED page as form 3 left it (16 words); drafts: the DRAFT page (8 words); out: 16 words.
inline void feed4(
    const volatile uint32_t* fed, const volatile uint32_t* drafts, uint32_t vocab, volatile uint32_t* out) {
    for (uint32_t r = 0; r < ROWS; ++r) {
        const uint32_t w = fed[r];
        uint32_t token = (w & DRAFT) ? drafts[r] : w;
        if (token >= vocab) {
            token = 0;
        }
        out[r] = token;
        out[ROWS + r] = fed[ROWS + r];
    }
}

// fed: the FED page as form 3 left it (16 words); drafts: the DRAFT page (8 words); out: 16 words.
inline void prev5(
    const volatile uint32_t* fed, const volatile uint32_t* drafts, uint32_t vocab, volatile uint32_t* out) {
    out[0] = 0;
    for (uint32_t r = 1; r < ROWS; ++r) {
        const uint32_t w = fed[r - 1];
        uint32_t token = (w & DRAFT) ? drafts[r - 1] : w;
        if (token >= vocab) {
            token = 0;
        }
        out[r] = token;
    }
    for (uint32_t r = ROWS; r < 2 * ROWS; ++r) {
        out[r] = 0;
    }
}

}  // namespace hy4w
