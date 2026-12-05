// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_tril shared classification + walk (op_design.md "The op in tile terms"). Both dataflow
// kernels include this header so the reader and the writer enumerate the identical nonzero list
// (and the writer the zero list) from the same three integers: d_eff, tensor_h_tiles,
// tensor_w_tiles. No d-dependent value is a CT arg (program reuse across diagonals, rule 4).

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace g6tril {

// ---- CT args (identical prefix in reader and writer) ----
constexpr uint32_t tensor_h_tiles = get_compile_time_arg_val(0);
constexpr uint32_t tensor_w_tiles = get_compile_time_arg_val(1);
constexpr uint32_t num_cores = get_compile_time_arg_val(2);
constexpr uint32_t block_tiles = get_compile_time_arg_val(3);
constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(4);
constexpr uint32_t cb_zero_tile = get_compile_time_arg_val(5);
constexpr uint32_t tile_bytes = get_compile_time_arg_val(6);
// Plan knobs (G6TrilPlan): all-zero faces of a partial tile by NoC write from MEM_ZEROS_BASE (reader),
// and zero output tiles written straight from MEM_ZEROS_BASE instead of a filled zero page (writer).
constexpr bool mask_face_noc_zero = get_compile_time_arg_val(7) != 0;
constexpr bool zero_from_mem_zeros = get_compile_time_arg_val(8) != 0;
// The nonzero list is split over the cores in reverse order, so its +1 extras land on the high cores
// and the zero list's on the low ones (per-core write count <= ceil(total / num_cores) + 1 -> balanced).
constexpr bool nz_reverse_cores = get_compile_time_arg_val(9) != 0;
// bank_stagger: each core walks its range starting at offset (core % count) and wraps, so the grid's
// concurrent first transfers start on different list ranks (different DRAM banks).
constexpr bool bank_stagger = get_compile_time_arg_val(10) != 0;
constexpr uint32_t num_common_ct_args = 11;

// ---- RT args ----
// common: [buffer_address, d_eff]; per-core: [core_index]
constexpr uint32_t COMMON_ARG_ADDR = 0;
constexpr uint32_t COMMON_ARG_D_EFF = 1;
constexpr uint32_t ARG_CORE_INDEX = 0;

constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t FACE_ELEMS = FACE_DIM * FACE_DIM;
constexpr uint32_t ELEM_BYTES = 2;  // bfloat16

static_assert(TILE_DIM == 32, "floor_div_tile shifts by log2(TILE_DIM) = 5");
constexpr int32_t TILE_DIM_I = static_cast<int32_t>(TILE_DIM);

// Floor division by TILE_DIM on int32 (C++ '/' truncates toward zero; an arithmetic shift floors).
FORCE_INLINE int32_t floor_div_tile(int32_t a) { return a >> 5; }

struct Classification {
    int32_t d;           // d_eff, clamped on the host to [-H, W-1]
    int32_t k_nz_max;    // tiles with k = tj - ti > k_nz_max are all zero
    int32_t k_full_max;  // tiles with k <= k_full_max are kept whole
};

FORCE_INLINE Classification classify(int32_t d) {
    return Classification{d, floor_div_tile(d + (TILE_DIM_I - 1)), floor_div_tile(d - (TILE_DIM_I - 1))};
}

// Number of nonzero tiles (prefix tj in [0, nz)) of tile row ti.
FORCE_INLINE uint32_t row_nz(const Classification& cl, uint32_t ti) {
    const int32_t v = static_cast<int32_t>(ti) + cl.k_nz_max + 1;
    if (v <= 0) {
        return 0;
    }
    return static_cast<uint32_t>(v) < tensor_w_tiles ? static_cast<uint32_t>(v) : tensor_w_tiles;
}

FORCE_INLINE uint32_t total_nz(const Classification& cl) {
    uint32_t n = 0;
    for (uint32_t ti = 0; ti < tensor_h_tiles; ++ti) {
        n += row_nz(cl, ti);
    }
    return n;
}

// Balanced +-1 split of a list of n items over num_cores.
struct Range {
    uint32_t begin;
    uint32_t count;
};

FORCE_INLINE Range core_range(uint32_t n, uint32_t core) {
    const uint32_t q = n / num_cores;
    const uint32_t rem = n % num_cores;
    return Range{core * q + (core < rem ? core : rem), q + (core < rem ? 1u : 0u)};
}

// The core's range of the nonzero list (reader and writer must agree: both call this).
FORCE_INLINE Range nz_core_range(uint32_t n_nz, uint32_t core) {
    return core_range(n_nz, nz_reverse_cores ? num_cores - 1 - core : core);
}

// Row-major walk over the nonzero list (zero == false: tj in [0, nz(ti))) or the zero list
// (zero == true: tj in [nz(ti), W_t)).
template <bool zero>
struct Walk {
    const Classification& cl;
    uint32_t ti;
    uint32_t tj;
    uint32_t row_end;  // exclusive tj bound of the current row's segment

    FORCE_INLINE uint32_t row_begin(uint32_t r) const { return zero ? row_nz(cl, r) : 0; }
    FORCE_INLINE uint32_t row_stop(uint32_t r) const { return zero ? tensor_w_tiles : row_nz(cl, r); }

    // Position the walk at list rank `rank` (must be < list size).
    FORCE_INLINE Walk(const Classification& c, uint32_t rank) : cl(c), ti(0), tj(0), row_end(0) { seek(rank); }

    FORCE_INLINE void seek(uint32_t rank) {
        for (ti = 0; ti < tensor_h_tiles; ++ti) {
            const uint32_t b = row_begin(ti);
            const uint32_t e = row_stop(ti);
            const uint32_t len = e - b;
            if (rank < len) {
                tj = b + rank;
                row_end = e;
                return;
            }
            rank -= len;
        }
    }

    FORCE_INLINE uint32_t page_id() const { return ti * tensor_w_tiles + tj; }

    // Advance to the next list element (call only when one exists).
    FORCE_INLINE void next() {
        ++tj;
        while (tj >= row_end) {
            ++ti;
            tj = row_begin(ti);
            row_end = row_stop(ti);
        }
    }
};

// A core's range of one list, walked from offset `rot` with wrap-around (rot = 0: plain order).
// Reader and writer build it from the same (range, core), so CB slot s is the same tile on both.
template <bool zero>
struct RangeWalk {
    Walk<zero> w;
    uint32_t begin;
    uint32_t count;
    uint32_t rot;
    uint32_t pos;  // position in the rotated order

    // Requires r.count > 0 (callers skip empty ranges).
    FORCE_INLINE RangeWalk(const Classification& c, const Range& r, uint32_t core) :
        w(c, r.begin + start_offset(r, core)), begin(r.begin), count(r.count), rot(start_offset(r, core)), pos(0) {}

    static FORCE_INLINE uint32_t start_offset(const Range& r, uint32_t core) {
        return (bank_stagger && r.count > 1) ? core % r.count : 0;
    }

    FORCE_INLINE uint32_t page_id() const { return w.page_id(); }
    FORCE_INLINE int32_t k() const { return static_cast<int32_t>(w.tj) - static_cast<int32_t>(w.ti); }

    // Advance to the next tile of the range (no-op past the last one).
    FORCE_INLINE void next() {
        if (pos + 1 >= count) {
            return;
        }
        ++pos;
        if (rot + pos == count) {
            w.seek(begin);  // wrap to the head of the range
        } else {
            w.next();
        }
    }
};

}  // namespace g6tril
