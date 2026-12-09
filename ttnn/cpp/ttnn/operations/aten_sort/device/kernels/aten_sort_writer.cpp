// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_sort writer (store_block, op_design.md): per tile row of this core, per output slab (2 value + 2 index pages).
// The output line is OUT_N elements: n for sort, k for topk (OUT_LINE_TILES pages per line; x keeps
// TENSOR_LINE_TILES pages per line for the nan_patch fetches). Columns >= k of a topk's last tile arrive zeroed from
// compute.
//   nan_patch          : every NaN value word in the valid rows (r < h_valid) is replaced by x's own word at
//                        (line r, its index): a 64-B face-row read of x into cb_nan_fetch, NAN_FETCH_SLOTS reads per
//                        barrier. NaN is the largest key, so a line's NaNs are one contiguous run at its end
//                        (ascending) or start (descending): within a tile's row segment the run touches the segment
//                        edge. The scan reads ONE edge word per valid row and walks inward only from a NaN edge —
//                        32 reads per page on NaN-free data instead of 1024.
//   zero_output_padding: rows >= h_valid of both pages are zeroed with NoC zero writes (partial tile rows only).
//   write              : the real pages (t < TENSOR_LINE_TILES) of both outputs, one barrier per slab.
// Dim kinds (Refinement 5): a work unit g is a tile row (last dim), a tile column (second_last) or a tile-position set
// (outer); output tile t of it is page (g / UNIT_STRIDE * OUT_LINE_TILES + t) * UNIT_STRIDE + g % UNIT_STRIDE (x's
// likewise with TENSOR_LINE_TILES). second_last: the lines are the columns c < w_valid and the ranks the rows, so
// nan_patch scans each column from its edge row, and rows >= the last output tile's ranks are zeroed (topk: real
// elements past k; sort: already zero). outer: every output tile is one rank of 1024 lines and restore rebuilt every
// NaN from the position word (no nan_patch); rows >= h_valid of a matrix's last tile row are zeroed. Garbage lanes
// (columns past x.shape[-1]) arrive zeroed from compute on both.
// long_merge_split (SPLIT, Refinement 5b): this core holds line tiles [tile_base, + LOCAL_TILES) of units first_unit +
// i * unit_step; it writes those of them that are output tiles. Across tiles its lines' NaNs restore to CANON_NAN (the
// position word has no room for a payload), so every valid word of an output tile is scanned (nan_patch_across).
// dtypes (Refinement 7): nan_patch runs for float32 values only (a bfloat16 NaN only has to stay a NaN; an int32 has no
// NaN); bfloat16 value pages are 2048-B tiles of 16-bit words (their padding rows zeroed in 32-B face rows).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/core_local_mem.h"

#include "aten_sort_args.hpp"
#include "aten_sort_common.h"
#include "aten_sort_dataflow_common.h"
#include "aten_sort_perf_zones.h"

namespace {

constexpr uint32_t TENSOR_LINE_TILES = get_compile_time_arg_val(0);
constexpr uint32_t OUT_N = get_compile_time_arg_val(1);             // output line length: n (sort) or k (topk)
constexpr bool DESCENDING = get_compile_time_arg_val(2) != 0;       // global order
constexpr uint32_t MATRIX_ROWS = get_compile_time_arg_val(3);       // x.shape[-2] (1 for rank 1)
constexpr uint32_t MATRIX_TILE_ROWS = get_compile_time_arg_val(4);  // ceil(MATRIX_ROWS / 32)
constexpr uint32_t NAN_FETCH_SLOTS = get_compile_time_arg_val(5);
constexpr uint32_t cb_values_out = get_compile_time_arg_val(6);
constexpr uint32_t cb_indices_out = get_compile_time_arg_val(7);
constexpr uint32_t cb_nan_fetch = get_compile_time_arg_val(8);
constexpr uint32_t SLAB_TILES = get_compile_time_arg_val(9);    // pop quantum of the output CBs (host single source)
constexpr uint32_t DIM_KIND = get_compile_time_arg_val(10);     // 0 last, 1 second_last, 2 outer (host DIM_KINDS)
constexpr uint32_t UNIT_STRIDE = get_compile_time_arg_val(11);  // pages between consecutive line tiles of a unit
constexpr uint32_t MATRIX_TILE_COLS = get_compile_time_arg_val(12);
constexpr uint32_t LAST_TILE_COLS = get_compile_time_arg_val(13);  // valid columns of a matrix's last tile column
constexpr uint32_t LOCAL_TILES = get_compile_time_arg_val(14);     // line tiles of a unit on this core
constexpr bool SPLIT = get_compile_time_arg_val(15) != 0;          // long_merge_split
constexpr uint32_t VALUE_KIND = get_compile_time_arg_val(16);      // x's dtype (aten_sort_common.h KIND_*)
constexpr uint32_t X_PAGE_BYTES = get_compile_time_arg_val(17);    // x's tile bytes (nan_patch fetches)
constexpr auto values_args = TensorAccessorArgs<aten_sort_args::writer_ct::COUNT>();
constexpr auto indices_args = TensorAccessorArgs<values_args.next_compile_time_args_offset()>();
constexpr auto x_args = TensorAccessorArgs<indices_args.next_compile_time_args_offset()>();

constexpr bool DIM_LAST = DIM_KIND == 0;
constexpr bool DIM_DOWN = DIM_KIND == 1;
constexpr bool DIM_ACROSS = DIM_KIND == 2;
// output tiles per unit (across: one per rank); the last one's valid ranks (last / second_last)
constexpr uint32_t OUT_LINE_TILES = DIM_ACROSS ? OUT_N : (OUT_N + aten_sort::TILE_DIM - 1) / aten_sort::TILE_DIM;
constexpr uint32_t OUT_LAST_RANKS =
    DIM_ACROSS ? aten_sort::TILE_DIM : OUT_N - aten_sort::TILE_DIM * (OUT_LINE_TILES - 1);
constexpr uint32_t OUT_SLABS_PER_LINE = (OUT_LINE_TILES + SLAB_TILES - 1) / SLAB_TILES;
constexpr uint32_t LOCAL_SLABS = (LOCAL_TILES + SLAB_TILES - 1) / SLAB_TILES;  // (topk_select: a 1-tile chunk)
// long_merge_split across an ascending range: its slabs arrive last first (aten_sort_compute.cpp emit_block), the NaN
// edge of the range first (AcrossNanWalk)
constexpr bool EMIT_REVERSED = SPLIT && DIM_ACROSS && !DESCENDING;
constexpr uint32_t LAST_TILE_ROW_ROWS = MATRIX_ROWS - aten_sort::TILE_DIM * (MATRIX_TILE_ROWS - 1);
constexpr uint32_t NAN_FETCH_ALIGN = aten_sort::FACE_ROW_BYTES;  // DRAM read alignment of a face row
constexpr bool PATCH_NANS = aten_sort::patches_nans(VALUE_KIND);
constexpr uint32_t VALUE_BYTES = aten_sort::value_bytes(VALUE_KIND);

// Valid rows of tile row g: the last tile row of every matrix may be partial.
inline uint32_t h_valid(uint32_t g) {
    return (g % MATRIX_TILE_ROWS == MATRIX_TILE_ROWS - 1) ? LAST_TILE_ROW_ROWS : aten_sort::TILE_DIM;
}

// Restore x's words for the CANON_NAN run of every valid row of the value page of line tile t, in place.
template <typename Patcher>
inline void nan_patch(
    Patcher& patcher,
    uint32_t values_l1,
    uint32_t indices_l1,
    uint32_t x_row_first_page,
    uint32_t t,
    uint32_t hv,
    uint32_t row_off = 0) {
    using aten_sort::tile_word_offset;
    volatile tt_l1_ptr uint32_t* values = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(values_l1);
    volatile tt_l1_ptr uint32_t* indices = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(indices_l1);
    // Valid columns of this output tile: [0, last_col]; the run of NaNs touches column 0 (descending) or last_col.
    const uint32_t last_col = (t + 1 == OUT_LINE_TILES) ? (OUT_N - 1) % aten_sort::TILE_DIM : aten_sort::TILE_DIM - 1;
    const uint32_t edge_col = DESCENDING ? 0 : last_col;
    for (uint32_t r = 0; r < hv; ++r) {
        uint32_t c = edge_col;
        while (true) {
            const uint32_t word = tile_word_offset(r, c);
            if (!aten_sort::is_nan_word(values[word])) {
                break;
            }
            patcher.patch(values + word, x_row_first_page, r + row_off, indices[word]);
            if (DESCENDING ? c == last_col : c == 0) {
                break;
            }
            c = DESCENDING ? c + 1 : c - 1;
        }
    }
    patcher.flush();
}

// second_last: restore x's words for the NaN run of every valid line (column c < wv) of the value page of output tile
// t of a unit whose line tile 0 is x page x_first, in place. A column's ranks run down its rows, so the run touches
// row 0 (descending) or the tile's last valid rank row, and only an edge word per column is read on NaN-free data.
template <typename Patcher>
inline void nan_patch_down(
    Patcher& patcher,
    uint32_t values_l1,
    uint32_t indices_l1,
    uint32_t x_first,
    uint32_t t,
    uint32_t wv,
    uint32_t col_off = 0) {
    using aten_sort::tile_word_offset;
    volatile tt_l1_ptr uint32_t* values = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(values_l1);
    volatile tt_l1_ptr uint32_t* indices = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(indices_l1);
    const uint32_t last_row = (t + 1 == OUT_LINE_TILES) ? OUT_LAST_RANKS - 1 : aten_sort::TILE_DIM - 1;
    const uint32_t edge_row = DESCENDING ? 0 : last_row;
    for (uint32_t c = 0; c < wv; ++c) {
        uint32_t r = edge_row;
        while (true) {
            const uint32_t word = tile_word_offset(r, c);
            if (!aten_sort::is_nan_word(values[word])) {
                break;
            }
            const uint32_t index = indices[word];
            patcher.patch_at(
                values + word,
                x_first + (index / aten_sort::TILE_DIM) * UNIT_STRIDE,
                index % aten_sort::TILE_DIM,
                c + col_off);
            if (DESCENDING ? r == last_row : r == 0) {
                break;
            }
            r = DESCENDING ? r + 1 : r - 1;
        }
    }
    patcher.flush();
}

// long_merge_split across tiles: an output tile is one rank of 1024 lines, so a NaN (restored as CANON_NAN: the across
// position word has no room for a payload on a long line) has no line edge inside its tile. Across this core's output
// tiles it does: NaN is the largest key, so in every lane the NaN ranks of the core's range are a suffix (ascending) or
// a prefix (descending) of it. The writer takes the range's tiles in walk order (compute emits an ascending range's
// slabs last first, EMIT_REVERSED), scans the first one (the edge) in full and then follows only the lanes that were
// NaN in the previous tile (a 1024-bit lane mask, empty on NaN-free data): one page scan per range instead of one per
// output tile (measured ~4 us each). x's word of lane (r, c) at index p is in x page x_first + p * UNIT_STRIDE.
struct AcrossNanWalk {
    uint32_t mask[aten_sort::TILE_DIM];  // bit w % 32 of word w / 32: lane at tile word w was NaN in the last tile
    bool edge;
    bool any;

    void begin_range() {
        edge = true;
        any = false;
    }

    static uint32_t row_of(uint32_t w) {
        return aten_sort::FACE_DIM * (w / (2 * aten_sort::FACE_WORDS)) +
               (w % aten_sort::FACE_WORDS) / aten_sort::FACE_DIM;
    }
    static uint32_t col_of(uint32_t w) {
        return aten_sort::FACE_DIM * ((w / aten_sort::FACE_WORDS) & 1) + w % aten_sort::FACE_DIM;
    }

    template <typename Patcher>
    void tile(Patcher& patcher, uint32_t values_l1, uint32_t indices_l1, uint32_t x_first, uint32_t hv) {
        using aten_sort::FACE_DIM;
        constexpr uint32_t TILE_WORDS = 4 * aten_sort::FACE_WORDS;
        volatile tt_l1_ptr uint32_t* values = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(values_l1);
        volatile tt_l1_ptr uint32_t* indices = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(indices_l1);
        auto patch = [&](uint32_t w) {
            const uint32_t r = row_of(w);
            patcher.patch_at(values + w, x_first + indices[w] * UNIT_STRIDE, r, col_of(w));
        };
        invalidate_l1_cache();          // the pages were written by the packer
        asm volatile("" ::: "memory");  // and the plain loads below stay after cb_wait_front
        if (edge) {
            // the whole page, a face row (16 contiguous words) at a time with a branch-free test; lanes past the
            // matrix's columns are zeros (compute), rows >= hv are zeroed after (never patched)
            edge = false;
            const uint32_t* words = reinterpret_cast<const uint32_t*>(values_l1);
            for (uint32_t w0 = 0; w0 < TILE_WORDS; w0 += FACE_DIM) {
                uint32_t hit = 0;
#pragma GCC unroll 16
                for (uint32_t j = 0; j < FACE_DIM; ++j) {
                    hit |= static_cast<uint32_t>(words[w0 + j] == aten_sort::CANON_NAN);
                }
                uint32_t bits = 0;
                if (hit != 0 && row_of(w0) < hv) {
                    for (uint32_t j = 0; j < FACE_DIM; ++j) {
                        if (values[w0 + j] == aten_sort::CANON_NAN) {
                            patch(w0 + j);
                            bits |= 1u << (w0 % aten_sort::TILE_DIM + j);
                        }
                    }
                }
                if (w0 % aten_sort::TILE_DIM == 0) {
                    mask[w0 / aten_sort::TILE_DIM] = bits;
                } else {
                    mask[w0 / aten_sort::TILE_DIM] |= bits;
                }
                any |= bits != 0;
            }
        } else if (any) {
            any = false;
            for (uint32_t m = 0; m < aten_sort::TILE_DIM; ++m) {
                uint32_t bits = mask[m];
                uint32_t kept = 0;
                while (bits != 0) {
                    const uint32_t b = __builtin_ctz(bits);
                    bits &= bits - 1;
                    const uint32_t w = aten_sort::TILE_DIM * m + b;
                    if (values[w] == aten_sort::CANON_NAN) {
                        patch(w);
                        kept |= 1u << b;
                    }
                }
                mask[m] = kept;
                any |= kept != 0;
            }
        }
        patcher.flush();
    }
};

}  // namespace

void kernel_main() {
    const uint32_t values_addr = get_common_arg_val<uint32_t>(aten_sort_args::writer_common::VALUES_ADDR);
    const uint32_t indices_addr = get_common_arg_val<uint32_t>(aten_sort_args::writer_common::INDICES_ADDR);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(aten_sort_args::writer_common::X_ADDR);
    const uint32_t first_unit = get_arg_val<uint32_t>(aten_sort_args::writer_rt::FIRST_UNIT);
    const uint32_t core_units = get_arg_val<uint32_t>(aten_sort_args::writer_rt::CORE_UNITS);
    const uint32_t unit_step = get_arg_val<uint32_t>(aten_sort_args::writer_rt::UNIT_STEP);
    const uint32_t tile_base =
        get_arg_val<uint32_t>(aten_sort_args::writer_rt::TILE_BASE);  // long_merge_split: this core's first line tile
    // this core's slabs of a unit's line that hold output tiles
    const uint32_t slab_begin = tile_base / SLAB_TILES;
    const uint32_t slab_end =
        (slab_begin + LOCAL_SLABS) < OUT_SLABS_PER_LINE ? slab_begin + LOCAL_SLABS : OUT_SLABS_PER_LINE;

    const uint32_t values_page_bytes = get_tile_size(cb_values_out);
    const uint32_t indices_page_bytes = get_tile_size(cb_indices_out);
    const auto values_acc = TensorAccessor(values_args, values_addr, values_page_bytes);
    const auto indices_acc = TensorAccessor(indices_args, indices_addr, indices_page_bytes);
    const auto x_acc = TensorAccessor(x_args, x_addr, X_PAGE_BYTES);

    Noc noc;
    // cb_nan_fetch is writer-private scratch (never pushed / popped); align its base to a face row.
    const uint32_t nan_base = (get_write_ptr(cb_nan_fetch) + NAN_FETCH_ALIGN - 1) & ~(NAN_FETCH_ALIGN - 1);
    aten_sort::NanPatcher<decltype(x_acc), NAN_FETCH_SLOTS> patcher{x_acc, nan_base};
    AcrossNanWalk across_nans;

#ifdef FACE_SPLIT
    // topk_select (Perf 2, moe_face_split; host defines of every topk_select program): unit u = half h = u % 2 of tile
    // row u / 2; compute packed the half's 16 lines into rows 0..15 (faces 0-1) of the output pages. The half's faces
    // go to bytes [h HALF, (h + 1) HALF) of the output page; rows past the tile row's valid lines zeroed first. A
    // matrix's last tile row of <= 16 rows has no half 1: its half 0 writes the whole pages (rows >= hv zeroed: faces
    // 2-3 entirely).
    static_assert((DIM_LAST || DIM_DOWN) && OUT_LINE_TILES == 1 && !SPLIT, "FACE_SPLIT: topk_select only");
    if constexpr (DIM_DOWN) {
        // second_last: unit u = half h of tile column u / 2 (lines = columns 16 h .. + 15). No transpose: acc's face 0
        // holds the half's ranks (rows < k) x lines (columns), face 2 zeros (rows >= k zeroed by compute, garbage
        // lanes too). Output page faces h <- L1 face 0, 2 + h <- L1 face 2; a matrix's last tile column of <= 16
        // columns has no half 1: its half 0 also writes faces 1 and 3 (L1 face 2's zeros).
        const uint32_t face_v = values_page_bytes / 4;
        const uint32_t face_i = indices_page_bytes / 4;
        for (uint32_t i = 0; i < core_units; ++i) {
            const uint32_t u = first_unit + i;
            const uint32_t g = u >> 1;
            const uint32_t h = u & 1;
            if (FS_LAST_VALID <= 16 && h == 1 && g % FS_PERIOD == FS_PERIOD - 1) {
                continue;
            }
            const uint32_t unit_outer = g / UNIT_STRIDE;
            const uint32_t unit_inner = g % UNIT_STRIDE;
            const uint32_t wv = (g % MATRIX_TILE_COLS == MATRIX_TILE_COLS - 1) ? LAST_TILE_COLS : aten_sort::TILE_DIM;
            const uint32_t wl = (wv - 16 * h) < 16 ? wv - 16 * h : 16;
            const bool whole = h == 0 && wv <= 16;
            const uint32_t x_first = unit_outer * TENSOR_LINE_TILES * UNIT_STRIDE + unit_inner;
            const uint32_t out_page = unit_outer * OUT_LINE_TILES * UNIT_STRIDE + unit_inner;
            MaybeDeviceZoneScope("W-unit");
            cb_wait_front(cb_values_out, SLAB_TILES);
            cb_wait_front(cb_indices_out, SLAB_TILES);
            const uint32_t values_l1 = get_read_ptr(cb_values_out);
            const uint32_t indices_l1 = get_read_ptr(cb_indices_out);
            if constexpr (PATCH_NANS) {
                nan_patch_down(patcher, values_l1, indices_l1, x_first, 0, wl, 16 * h);
            }
            noc_async_write(values_l1, values_acc.get_noc_addr(out_page, h * face_v), face_v);
            noc_async_write(values_l1 + 2 * face_v, values_acc.get_noc_addr(out_page, (2 + h) * face_v), face_v);
            noc_async_write(indices_l1, indices_acc.get_noc_addr(out_page, h * face_i), face_i);
            noc_async_write(indices_l1 + 2 * face_i, indices_acc.get_noc_addr(out_page, (2 + h) * face_i), face_i);
            if (whole) {
                noc_async_write(values_l1 + 2 * face_v, values_acc.get_noc_addr(out_page, face_v), face_v);
                noc_async_write(values_l1 + 2 * face_v, values_acc.get_noc_addr(out_page, 3 * face_v), face_v);
                noc_async_write(indices_l1 + 2 * face_i, indices_acc.get_noc_addr(out_page, face_i), face_i);
                noc_async_write(indices_l1 + 2 * face_i, indices_acc.get_noc_addr(out_page, 3 * face_i), face_i);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_values_out, SLAB_TILES);
            cb_pop_front(cb_indices_out, SLAB_TILES);
        }
        return;
    } else {
        constexpr uint32_t ROW_V = aten_sort::FACE_DIM * VALUE_BYTES;  // bytes of one face row of a value page
        constexpr uint32_t ROW_I = aten_sort::FACE_ROW_BYTES;
        const uint32_t half_v = values_page_bytes / 2;
        const uint32_t half_i = indices_page_bytes / 2;
        const uint32_t face_v = half_v / 2;
        const uint32_t face_i = half_i / 2;
        for (uint32_t i = 0; i < core_units; ++i) {
            const uint32_t u = first_unit + i;
            const uint32_t g = u >> 1;
            const uint32_t h = u & 1;
            if (FS_LAST_VALID <= 16 && h == 1 && g % FS_PERIOD == FS_PERIOD - 1) {
                continue;
            }
            const uint32_t hv = h_valid(g);
            const uint32_t hl = (hv - 16 * h) < 16 ? hv - 16 * h : 16;  // lines of this half (>= 1)
            const bool whole_page = h == 0 && hv <= 16;
            MaybeDeviceZoneScope("W-unit");
            cb_wait_front(cb_values_out, SLAB_TILES);
            cb_wait_front(cb_indices_out, SLAB_TILES);
            const uint32_t values_l1 = get_read_ptr(cb_values_out);
            const uint32_t indices_l1 = get_read_ptr(cb_indices_out);
            if constexpr (PATCH_NANS) {
                nan_patch(patcher, values_l1, indices_l1, g * TENSOR_LINE_TILES, 0, hl, 16 * h);
            }
            bool zeros = false;
            if (hl < 16) {
                // rows hl..15 of faces 0-1 (the half's L1 rows)
                noc.async_write_zeros(CoreLocalMem<uint32_t>(values_l1 + hl * ROW_V), (16 - hl) * ROW_V);
                noc.async_write_zeros(CoreLocalMem<uint32_t>(values_l1 + face_v + hl * ROW_V), (16 - hl) * ROW_V);
                noc.async_write_zeros(CoreLocalMem<uint32_t>(indices_l1 + hl * ROW_I), (16 - hl) * ROW_I);
                noc.async_write_zeros(CoreLocalMem<uint32_t>(indices_l1 + face_i + hl * ROW_I), (16 - hl) * ROW_I);
                zeros = true;
            }
            if (whole_page) {
                noc.async_write_zeros(CoreLocalMem<uint32_t>(values_l1 + half_v), half_v);
                noc.async_write_zeros(CoreLocalMem<uint32_t>(indices_l1 + half_i), half_i);
                zeros = true;
            }
            if (zeros) {
                noc.write_zeros_l1_barrier();
            }
            noc_async_write(values_l1, values_acc.get_noc_addr(g, h * half_v), half_v);
            noc_async_write(indices_l1, indices_acc.get_noc_addr(g, h * half_i), half_i);
            if (whole_page) {
                noc_async_write(values_l1 + half_v, values_acc.get_noc_addr(g, half_v), half_v);
                noc_async_write(indices_l1 + half_i, indices_acc.get_noc_addr(g, half_i), half_i);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_values_out, SLAB_TILES);
            cb_pop_front(cb_indices_out, SLAB_TILES);
        }
        return;
    }
#endif
    for (uint32_t i = 0; i < core_units; ++i) {
        const uint32_t g = first_unit + i * unit_step;
        const uint32_t unit_outer = g / UNIT_STRIDE;
        const uint32_t unit_inner = g % UNIT_STRIDE;
        // valid lane rows: a tile row's lines (last), a tile's rows in its matrix (outer); ranks (second_last)
        const uint32_t hv =
            DIM_LAST ? h_valid(g) : (DIM_ACROSS ? h_valid(unit_inner / MATRIX_TILE_COLS) : aten_sort::TILE_DIM);
        // valid lanes of a second_last unit: the columns of its tile column
        const uint32_t wv = (g % MATRIX_TILE_COLS == MATRIX_TILE_COLS - 1) ? LAST_TILE_COLS : aten_sort::TILE_DIM;
        const uint32_t x_row_first_page = unit_outer * TENSOR_LINE_TILES * UNIT_STRIDE + unit_inner;
        const uint32_t out_row_first_page = unit_outer * OUT_LINE_TILES * UNIT_STRIDE + unit_inner;
        across_nans.begin_range();
        MaybeDeviceZoneScope("W-unit");  // the unit's output slabs (incl. the wait for emit)
        for (uint32_t step = slab_begin; step < slab_end; ++step) {
            const uint32_t s = EMIT_REVERSED ? slab_begin + slab_end - 1 - step : step;
            cb_wait_front(cb_values_out, SLAB_TILES);
            cb_wait_front(cb_indices_out, SLAB_TILES);
            const uint32_t values_l1 = get_read_ptr(cb_values_out);
            const uint32_t indices_l1 = get_read_ptr(cb_indices_out);
            const uint32_t t0 = SLAB_TILES * s;
            const uint32_t real_tiles = (OUT_LINE_TILES - t0) < SLAB_TILES ? (OUT_LINE_TILES - t0) : SLAB_TILES;

            for (uint32_t kk = 0; kk < real_tiles; ++kk) {
                const uint32_t k = EMIT_REVERSED ? real_tiles - 1 - kk : kk;
                if constexpr (!PATCH_NANS) {
                    // nothing to restore: bfloat16 NaNs stay NaNs, int32 has none
                } else if constexpr (DIM_LAST) {
                    nan_patch(
                        patcher,
                        values_l1 + k * values_page_bytes,
                        indices_l1 + k * indices_page_bytes,
                        x_row_first_page,
                        t0 + k,
                        hv);
                } else if constexpr (DIM_DOWN) {
                    nan_patch_down(
                        patcher,
                        values_l1 + k * values_page_bytes,
                        indices_l1 + k * indices_page_bytes,
                        x_row_first_page,
                        t0 + k,
                        wv);
                } else if constexpr (SPLIT) {  // across tiles (short across lines restore NaNs bit-exact in compute)
                    across_nans.tile(
                        patcher,
                        values_l1 + k * values_page_bytes,
                        indices_l1 + k * indices_page_bytes,
                        x_row_first_page,
                        hv);
                }
            }
            if (hv < aten_sort::TILE_DIM) {
                for (uint32_t k = 0; k < real_tiles; ++k) {
                    aten_sort::zero_padding_rows<VALUE_BYTES>(noc, values_l1 + k * values_page_bytes, hv);
                    aten_sort::zero_padding_rows(noc, indices_l1 + k * indices_page_bytes, hv);
                }
                noc.write_zeros_l1_barrier();
            }
            if constexpr (DIM_DOWN && OUT_LAST_RANKS < aten_sort::TILE_DIM) {
                // the last output tile's rows past the line's ranks (topk: rows >= k % 32 hold unselected elements)
                if (t0 + real_tiles == OUT_LINE_TILES) {
                    const uint32_t k = real_tiles - 1;
                    aten_sort::zero_padding_rows<VALUE_BYTES>(noc, values_l1 + k * values_page_bytes, OUT_LAST_RANKS);
                    aten_sort::zero_padding_rows(noc, indices_l1 + k * indices_page_bytes, OUT_LAST_RANKS);
                    noc.write_zeros_l1_barrier();
                }
            }
            for (uint32_t k = 0; k < real_tiles; ++k) {
                noc_async_write(
                    values_l1 + k * values_page_bytes,
                    values_acc.get_noc_addr(out_row_first_page + (t0 + k) * UNIT_STRIDE),
                    values_page_bytes);
                noc_async_write(
                    indices_l1 + k * indices_page_bytes,
                    indices_acc.get_noc_addr(out_row_first_page + (t0 + k) * UNIT_STRIDE),
                    indices_page_bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_values_out, SLAB_TILES);
            cb_pop_front(cb_indices_out, SLAB_TILES);
        }
    }
}
