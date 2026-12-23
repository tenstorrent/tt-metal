// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The sparse 2D dispatch's shared kernel constants and span helpers. The mesh constants come in as named compile-time
// args (sparse_dispatch_2d_names.hpp):
//   mesh_rows, mesh_columns    mesh rows / columns
//   rows_per_chip              own rows a chip
//   last_generation            (C - 1) + (R - 1) - 1: the last END generation
//   route_words                route words per own row (1: mask | order << 16 | link << 17;
//                              2: mask, order | link << 1)
//   wrap_x, wrap_y             0 / 1: the axis is a ring
//   balanced_spans             0 / 1 (rf-pstep2, DSV41_RFP2_DISPATCH_BAL): 1: the ring tables below are built here with
//   the
//                              balanced policy and GMAX is their reach's last generation (not last_generation)
// and the two ring span tables as defines (comma lists, which initialise the arrays below):
//   SPARSE_DISPATCH_XRING, SPARSE_DISPATCH_YRING   ring_table(C, wrap_x), ring_table(R, wrap_y)
//
// Manifest entries are 16 bytes: word 0 = slot, hops left, generation, order (or END and the generation), word 1 = the
// destination mask (sparse_dispatch_2d_layout.hpp has the fields). A port core's semaphore words (`words`, 16 B apart):
// the rings' three entry counters, then the neighbour fence's ready word.

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../sparse_dispatch_2d_layout.hpp"
#include "../sparse_dispatch_2d_names.hpp"

namespace sparse_dispatch {

namespace lay = sparse_dispatch_2d_layout;

// A port core of another chip only (one program for the mesh, common/chip_program.hpp): the reader's direction arg
// or the sender's ready x is this, and the kernel returns.
constexpr uint32_t IDLE_PORT = lay::kIdlePort;

constexpr uint32_t R = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kMeshRows);
constexpr uint32_t C = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kMeshColumns);
constexpr uint32_t S = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kRowsPerChip);
constexpr uint32_t GMAX_HOST = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kLastGeneration);
constexpr bool WRAP_X = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kWrapX) != 0;
constexpr bool WRAP_Y = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kWrapY) != 0;
// ring spans by the destination mask rotated to the position (a ring looks the same from every chip: 2^n x 2 bytes, not
// n x 2^n x 2, which an 8-ring would put at 4 KB of the RISC's local memory); a line's span needs no table
constexpr uint8_t XRING_HOST[WRAP_X ? (1u << C) * 2 : 1] = {SPARSE_DISPATCH_XRING};
constexpr uint8_t YRING_HOST[WRAP_Y ? (1u << R) * 2 : 1] = {SPARSE_DISPATCH_YRING};
constexpr bool BALANCED = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kBalancedSpans) != 0;
// (rf-pstep2, balanced_spans) ring span tables built at compile time, balanced policy: among the (a, b) arcs
// (a hops forward, b backward from position 0) covering every set position of the rotated mask, the smallest max(a, b),
// then the smallest a + b, then (a, b) order; `tie` picks the second of several. (The host's ring_table minimises a + b
// first: on an 8-ring a mask at offsets 1..6 goes 6 hops one way; balanced it goes at most 4.)
template <uint32_t n>
constexpr uint8_t bal_entry(uint32_t tmask, uint32_t tie) {
    bool any = false;
    for (uint32_t x = 1; x < n; ++x) {
        any = any || ((tmask >> x) & 1u);
    }
    if (!any) {
        return 0;
    }
    uint32_t best_m = 255, best_s = 255;
    for (uint32_t pass = 0; pass < 2; ++pass) {
        uint32_t seen = 0;
        uint8_t first = 0;
        for (uint32_t a = 0; a < n; ++a) {
            for (uint32_t b = 0; b + a < n; ++b) {
                bool covers = true;
                for (uint32_t o = 1; o < n; ++o) {
                    if (((tmask >> o) & 1u) && !(o <= a || n - o <= b)) {
                        covers = false;
                    }
                }
                if (!covers) {
                    continue;
                }
                const uint32_t m = a > b ? a : b, s = a + b;
                if (pass == 0) {
                    if (m < best_m || (m == best_m && s < best_s)) {
                        best_m = m;
                        best_s = s;
                    }
                } else if (m == best_m && s == best_s) {
                    const uint8_t v = static_cast<uint8_t>(a | (b << 4));
                    if (seen == 0) {
                        first = v;
                    } else if (seen == 1 && tie == 1) {
                        return v;
                    }
                    ++seen;
                }
            }
        }
        if (pass == 1) {
            return first;
        }
    }
    return 0;
}
template <uint32_t n, bool wrap>
struct BalRing {
    uint8_t v[wrap ? (1u << n) * 2 : 1];
    constexpr BalRing() : v{} {
        if (wrap) {
            for (uint32_t rm = 0; rm < (1u << n); ++rm) {
                for (uint32_t tie = 0; tie < 2; ++tie) {
                    v[rm * 2 + tie] = bal_entry<n>(rm, tie);
                }
            }
        }
    }
};
// the most hops a ring table's span goes one way (a line: n - 1)
template <uint32_t n, bool wrap>
constexpr uint32_t ring_reach(const uint8_t* t, uint32_t len) {
    if (!wrap) {
        return n - 1;
    }
    uint32_t m = 0;
    for (uint32_t i = 0; i < len; ++i) {
        const uint32_t f = t[i] & 15u, b = t[i] >> 4;
        m = f > m ? f : m;
        m = b > m ? b : m;
    }
    return m;
}
constexpr BalRing<C, WRAP_X && BALANCED> XRING_BAL{};
constexpr BalRing<R, WRAP_Y && BALANCED> YRING_BAL{};
constexpr const uint8_t* XRING = BALANCED ? XRING_BAL.v : XRING_HOST;
constexpr const uint8_t* YRING = BALANCED ? YRING_BAL.v : YRING_HOST;
// a row goes at most reach_x + reach_y hops (one leg an axis) and its last hop makes no entry
constexpr uint32_t BAL_REACH =
    ring_reach<C, WRAP_X>(XRING_BAL.v, sizeof(XRING_BAL.v)) + ring_reach<R, WRAP_Y>(YRING_BAL.v, sizeof(YRING_BAL.v));
constexpr uint32_t GMAX = BALANCED ? (BAL_REACH >= 1 ? BAL_REACH - 1 : 0) : GMAX_HOST;
static_assert(GMAX <= GMAX_HOST, "sparse_dispatch_2d: balanced END depth above the host's");
constexpr uint32_t END = lay::kEndBit;
constexpr uint32_t SKIP = lay::kSkipBit;
constexpr uint32_t META_WORDS = lay::kEntryWords;
constexpr uint32_t SEM_STRIDE = 16;  // bytes between the semaphore words
constexpr uint32_t READY_SEM = 3;    // the fence's ready word (after the three ring counters)

constexpr uint32_t RW = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kRouteWords);
FORCE_INLINE uint32_t route_mask(const uint32_t* w, uint32_t t) {
    return RW == 2 ? w[2 * t] : lay::kMaskInWord.get(w[t]);
}
FORCE_INLINE uint32_t route_flags(const uint32_t* w, uint32_t t) {
    return RW == 2 ? w[2 * t + 1] : lay::kFlagsInWord.get(w[t]);
}
FORCE_INLINE uint32_t tie_of(uint32_t t) { return ((t * lay::kHashMultiplier) >> lay::kRingTieBit) & 1; }
// hops forward / backward (lay::span_byte) from pos covering mask m's set positions (pos itself ignored)
template <uint32_t n, bool wrap>
FORCE_INLINE uint32_t span_of(const uint8_t* ring, uint32_t pos, uint32_t m, uint32_t t) {
    m &= ~(1u << pos) & ((1u << n) - 1);
    if (m == 0) {
        return 0;
    }
    if constexpr (wrap) {
        return ring[(((m >> pos) | (m << (n - pos))) & ((1u << n) - 1)) * 2 + tie_of(t)];
    } else {
        const uint32_t hi = 31 - __builtin_clz(m), lo = __builtin_ctz(m);
        return lay::span_byte(hi > pos ? hi - pos : 0, lo < pos ? pos - lo : 0);
    }
}
FORCE_INLINE uint32_t xspan(uint32_t pos, uint32_t cm, uint32_t t) { return span_of<C, WRAP_X>(XRING, pos, cm, t); }
FORCE_INLINE uint32_t yspan(uint32_t pos, uint32_t rm, uint32_t t) { return span_of<R, WRAP_Y>(YRING, pos, rm, t); }
// columns holding a destination (any row)
FORCE_INLINE uint32_t cols_of(uint32_t m) {
    uint32_t cm = 0;
    for (uint32_t r = 0; r < R; ++r) {
        cm |= (m >> (r * C)) & ((1u << C) - 1);
    }
    return cm;
}
// rows holding a destination (any column)
FORCE_INLINE uint32_t rows_of(uint32_t m) {
    uint32_t rm = 0;
    for (uint32_t r = 0; r < R; ++r) {
        rm |= (((m >> (r * C)) & ((1u << C) - 1)) != 0) << r;
    }
    return rm;
}
// destinations in column c, as a row mask
FORCE_INLINE uint32_t rows_in_col(uint32_t m, uint32_t c) {
    uint32_t rm = 0;
    for (uint32_t r = 0; r < R; ++r) {
        rm |= ((m >> (r * C + c)) & 1) << r;
    }
    return rm;
}
// destinations in row r, as a column mask
FORCE_INLINE uint32_t cols_in_row(uint32_t m, uint32_t r) { return (m >> (r * C)) & ((1u << C) - 1); }

// The reader (own rows) and the sender (what the next chip does with a row) must compute the same spans, or the tree
// breaks: both go through these two.
// the span of a row's first leg along an axis from chip (r, c): over every column (or row) holding a destination
FORCE_INLINE uint32_t first_leg_span(bool axis_x, uint32_t r, uint32_t c, uint32_t m, uint32_t t) {
    return axis_x ? xspan(c, cols_of(m), t) : yspan(r, rows_of(m), t);
}
// the span of a row's turn at chip (r, c) into an axis: over the destinations in the chip's own row (or column)
FORCE_INLINE uint32_t turn_span(bool into_x, uint32_t r, uint32_t c, uint32_t m, uint32_t t) {
    return into_x ? xspan(c, cols_in_row(m, r), t) : yspan(r, rows_in_col(m, c), t);
}

}  // namespace sparse_dispatch
