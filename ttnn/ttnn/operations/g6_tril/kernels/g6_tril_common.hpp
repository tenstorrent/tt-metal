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
// Refinement 2 knobs (G6TrilPlan):
// mask_split: a partial tile is written to the output face by face. Zero faces go straight from
//   MEM_ZEROS_BASE to DRAM, kept faces from the CB slot, and the partial faces are masked in parallel:
//   the reader masks + writes the even-ordinal ones, the writer the odd-ordinal ones. The reader pushes
//   a block as soon as it lands (before masking).
constexpr bool mask_split = get_compile_time_arg_val(11) != 0;
// reader_zero_pct: percentage of the core's zero-list range the reader writes (the tail of the range,
//   issued after its first read barrier, from its own zero page); the writer writes the head.
constexpr uint32_t reader_zero_pct = get_compile_time_arg_val(12);
constexpr uint32_t cb_reader_zero_tile = get_compile_time_arg_val(13);
// read_trid: each tile of a block is read under its own transaction id and handed to the writer as soon
//   as it lands (per-tile push; the block still totals block_tiles pushed, so the ring stays aligned).
constexpr bool read_trid = get_compile_time_arg_val(14) != 0;
constexpr uint32_t num_common_ct_args = 15;

// ---- RT args ----
// common: [buffer_address, d_eff, output_address]; per-core: [core_index]
constexpr uint32_t COMMON_ARG_ADDR = 0;
constexpr uint32_t COMMON_ARG_D_EFF = 1;
constexpr uint32_t COMMON_ARG_OUT_ADDR = 2;  // the reader's face / zero writes (mask_split, reader_zero_pct)
constexpr uint32_t ARG_CORE_INDEX = 0;

constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t FACE_ELEMS = FACE_DIM * FACE_DIM;
constexpr uint32_t ELEM_BYTES = 2;  // bfloat16

static_assert(TILE_DIM == 32, "floor_div_tile shifts by log2(TILE_DIM) = 5");
constexpr int32_t TILE_DIM_I = static_cast<int32_t>(TILE_DIM);

constexpr uint32_t FACE_BYTES = FACE_ELEMS * ELEM_BYTES;
constexpr uint32_t FACES_PER_TILE = 4;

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

// The core's zero-list range split between the writer (head) and the reader (tail, reader_zero_pct).
FORCE_INLINE Range reader_zero_part(const Range& zr) {
    const uint32_t n = zr.count * reader_zero_pct / 100;
    return Range{zr.begin + zr.count - n, n};
}
FORCE_INLINE Range writer_zero_part(const Range& zr) { return Range{zr.begin, zr.count - reader_zero_part(zr).count}; }

// ---- partial-tile mask (face granular) ----
enum class FaceClass : uint32_t { Kept, Zero, Partial };

// Face-local diagonal offset of face f of a tile whose tile-local offset is t: element (rl, cl) of the
// face is kept iff cl - rl <= tf.
FORCE_INLINE int32_t face_offset(int32_t t, uint32_t f) {
    constexpr int32_t F = static_cast<int32_t>(FACE_DIM);
    return t - static_cast<int32_t>(f & 1u) * F + static_cast<int32_t>(f >> 1) * F;
}

FORCE_INLINE FaceClass face_class(int32_t tf) {
    constexpr int32_t F = static_cast<int32_t>(FACE_DIM);
    if (tf >= F - 1) {
        return FaceClass::Kept;
    }
    return tf < -(F - 1) ? FaceClass::Zero : FaceClass::Partial;
}

// Zero word column j (bf16 columns 2j, 2j+1) of rows [0, n) of one face: straight-line u32 stores at
// a 32 B row stride, entered by a fall-through switch (RISC L1 stores are ~1.6 cycles each unrolled,
// ~3.3 in a counted loop, so one dispatch per word column instead of one per row or per store).
FORCE_INLINE void zero_face_word_column(volatile tt_l1_ptr uint32_t* col, uint32_t n) {
    static_assert(FACE_DIM == 16, "one face is sixteen rows of eight u32 words");
    constexpr uint32_t S = FACE_DIM / 2;  // u32 words per face row
    switch (n) {
        case 16: col[15 * S] = 0; [[fallthrough]];
        case 15: col[14 * S] = 0; [[fallthrough]];
        case 14: col[13 * S] = 0; [[fallthrough]];
        case 13: col[12 * S] = 0; [[fallthrough]];
        case 12: col[11 * S] = 0; [[fallthrough]];
        case 11: col[10 * S] = 0; [[fallthrough]];
        case 10: col[9 * S] = 0; [[fallthrough]];
        case 9: col[8 * S] = 0; [[fallthrough]];
        case 8: col[7 * S] = 0; [[fallthrough]];
        case 7: col[6 * S] = 0; [[fallthrough]];
        case 6: col[5 * S] = 0; [[fallthrough]];
        case 5: col[4 * S] = 0; [[fallthrough]];
        case 4: col[3 * S] = 0; [[fallthrough]];
        case 3: col[2 * S] = 0; [[fallthrough]];
        case 2: col[1 * S] = 0; [[fallthrough]];
        case 1: col[0] = 0; [[fallthrough]];
        default: break;
    }
}

// Zero the dropped positions (cl - rl > tf) of one partial face in L1, by word column j (columns 2j,
// 2j+1): rows [0, 2j - tf) drop the whole word and row 2j - tf drops column 2j + 1 only.
FORCE_INLINE void mask_partial_face(uint32_t face_addr, int32_t tf) {
    constexpr int32_t F = static_cast<int32_t>(FACE_DIM);
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(face_addr);
    volatile tt_l1_ptr uint16_t* elems = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(face_addr);
    for (int32_t j = 0; j < F / 2; ++j) {
        const int32_t n = 2 * j - tf;  // whole-word rows [0, n); row n has only column 2j+1 dropped
        if (n <= 0) {
            if (n == 0) {
                elems[2 * j + 1] = 0;
            }
            continue;
        }
        zero_face_word_column(words + j, n < F ? static_cast<uint32_t>(n) : FACE_DIM);
        if (n < F) {
            elems[static_cast<uint32_t>(n) * FACE_DIM + 2 * j + 1] = 0;
        }
    }
}

// mask_split: write one partial tile's share to the output, face by face. The reader owns the
// even-ordinal partial faces (mine_parity = 0), the writer the odd ones (1); the writer also owns every
// kept face (from the slot) and zero face (from MEM_ZEROS_BASE, MEM_ZEROS_SIZE == FACE_BYTES), issued
// before it masks its own partial faces. The caller's write barrier covers every write issued here.
template <uint32_t mine_parity, typename Accessor>
FORCE_INLINE void write_partial_tile_share(const Accessor& out_acc, uint32_t page, uint32_t tile_addr, int32_t t) {
    static_assert(MEM_ZEROS_SIZE == FACE_BYTES, "a zero face is one MEM_ZEROS_BASE write");
    constexpr bool is_writer = mine_parity == 1;
    if constexpr (is_writer) {
        for (uint32_t f = 0; f < FACES_PER_TILE; ++f) {
            const FaceClass c = face_class(face_offset(t, f));
            if (c == FaceClass::Kept) {
                noc_async_write(tile_addr + f * FACE_BYTES, out_acc.get_noc_addr(page, f * FACE_BYTES), FACE_BYTES);
            } else if (c == FaceClass::Zero) {
                noc_async_write(MEM_ZEROS_BASE, out_acc.get_noc_addr(page, f * FACE_BYTES), FACE_BYTES);
            }
        }
    }
    uint32_t ordinal = 0;
    for (uint32_t f = 0; f < FACES_PER_TILE; ++f) {
        const int32_t tf = face_offset(t, f);
        if (face_class(tf) != FaceClass::Partial) {
            continue;
        }
        if ((ordinal++ & 1u) == mine_parity) {
            const uint32_t face_addr = tile_addr + f * FACE_BYTES;
            mask_partial_face(face_addr, tf);
            noc_async_write(face_addr, out_acc.get_noc_addr(page, f * FACE_BYTES), FACE_BYTES);
        }
    }
}

}  // namespace g6tril
