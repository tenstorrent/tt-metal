// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// matmul_reduce_scatter — shared device-side geometry: the lanes' piece tables and the walk over a link's share of a
// piece (the stream order every worker on every chip agrees on). Host side: matmul_reduce_scatter_program_descriptor.py
// (table_words, lane_geo_words, share_cores).

#pragma once

#include <cstdint>

#ifndef MaybeDeviceZoneScope
#if defined(__has_include)
#if __has_include("ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp")
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#endif
#endif
#endif
#ifndef MaybeDeviceZoneScope
#include "api/debug/kernel_profiler.hpp"
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif

namespace mrs {

constexpr uint32_t TB = 2048;  // bf16 tile bytes
constexpr uint32_t MAX_LANES = 2;
constexpr uint32_t MAX_LANE_EXTENT = 32;

struct Piece {
    uint32_t r0, c0, h, w, grp;
};

// One piece-table entry: two words (r0 | c0 << 16, h | w << 16 | group << 30).
inline Piece piece_from(uint32_t w0, uint32_t w1) {
    return Piece{w0 & 0xFFFF, w0 >> 16, w1 & 0xFFFF, (w1 >> 16) & 0x3FFF, w1 >> 30};
}

struct LaneGeo {
    uint32_t mt, nt, gm, gn, P, orient;
    uint32_t tab;      // common-arg index of entry 0 of the piece table
    uint32_t npieces;  // entries
    uint32_t xs[MAX_LANE_EXTENT];
    uint32_t ys[MAX_LANE_EXTENT];

    // NoC coordinates of the lane core at grid position (gi = M index, gj = N index).
    inline uint32_t core_x(uint32_t gi, uint32_t gj) const { return orient == 0 ? xs[gj] : xs[gi]; }
    inline uint32_t core_y(uint32_t gi, uint32_t gj) const { return orient == 0 ? ys[gi] : ys[gj]; }
    inline Piece piece(uint32_t k) const {
        return piece_from(get_common_arg_val<uint32_t>(tab + 2 * k), get_common_arg_val<uint32_t>(tab + 2 * k + 1));
    }
};

// Worker common args: [nlanes, (npieces, table...) per lane, (mt nt gm gn P orient nx ny xs.. ys..) per lane].
inline uint32_t parse_lanes(LaneGeo* lanes) {
    uint32_t i = 0;
    const uint32_t nl = get_common_arg_val<uint32_t>(i++);
    for (uint32_t l = 0; l < nl; ++l) {
        lanes[l].npieces = get_common_arg_val<uint32_t>(i);
        lanes[l].tab = i + 1;
        i += 1 + 2 * lanes[l].npieces;
    }
    for (uint32_t l = 0; l < nl; ++l) {
        LaneGeo& g = lanes[l];
        g.mt = get_common_arg_val<uint32_t>(i++);
        g.nt = get_common_arg_val<uint32_t>(i++);
        g.gm = get_common_arg_val<uint32_t>(i++);
        g.gn = get_common_arg_val<uint32_t>(i++);
        g.P = get_common_arg_val<uint32_t>(i++);
        g.orient = get_common_arg_val<uint32_t>(i++);
        const uint32_t nx = get_common_arg_val<uint32_t>(i++);
        const uint32_t ny = get_common_arg_val<uint32_t>(i++);
        for (uint32_t j = 0; j < nx; ++j) {
            g.xs[j] = get_common_arg_val<uint32_t>(i++);
        }
        for (uint32_t j = 0; j < ny; ++j) {
            g.ys[j] = get_common_arg_val<uint32_t>(i++);
        }
    }
    return nl;
}

inline uint32_t clamp_extent(uint32_t total, uint32_t off, uint32_t cap) {
    if (total <= off) {
        return 0;
    }
    const uint32_t v = total - off;
    return v < cap ? v : cap;
}

// Walk link `link`'s share of piece p in stream order. Per core: f_core_begin(gi, gj), then f_run(gi, gj, a, hv, wv)
// for each valid row a (wv contiguous tiles at slot offset a * nt), then f_core_end(gi, gj).
template <typename FB, typename FR, typename FE>
inline void walk_share(
    const LaneGeo& g, const Piece& p, uint32_t link, uint32_t L, FB&& f_core_begin, FR&& f_run, FE&& f_core_end) {
    const uint32_t n = g.gm * g.gn;
    for (uint32_t q = link; q < n; q += L) {
        const uint32_t gi = q / g.gn, gj = q - (q / g.gn) * g.gn;
        const uint32_t hv = clamp_extent(p.h, gi * g.mt, g.mt);
        const uint32_t wv = clamp_extent(p.w, gj * g.nt, g.nt);
        f_core_begin(gi, gj);
        if (wv > 0) {
            for (uint32_t a = 0; a < hv; ++a) {
                f_run(gi, gj, a, wv);
            }
        }
        f_core_end(gi, gj);
    }
}

inline uint32_t share_cores(const LaneGeo& g, uint32_t link, uint32_t L) {
    const uint32_t n = g.gm * g.gn;
    return n > link ? (n - link + L - 1) / L : 0;
}

// Landing slot -> first scratch page: a slot's PK tiles sit consecutively in one DRAM bank.
inline uint32_t slot_page(uint32_t slot, uint32_t PK, uint32_t NB) { return (slot / NB) * PK * NB + slot % NB; }

}  // namespace mrs
