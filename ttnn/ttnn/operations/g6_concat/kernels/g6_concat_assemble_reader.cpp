// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

// General reader of g6_concat (regime "assemble", NCRISC): every call the page_copy / row_gather /
// page_push regimes do not take (sharded tensors, ranks other than 3-4, groups, last-dim joins that
// cut inside a tile or a stick, integer dtypes, many inputs, zero-size inputs, sub_core_grids).
//
// Each output page (a 32x32 tile, or a row-major page = a stick or the shard-width piece of one) is
// built in its cb_output_pages slot from runs of source elements. A run that is a whole source page
// at the same geometry is one NoC read straight into the slot; any other run stages its source page
// in cb_source_page and is copied element run by element run (within face rows for tiles) by the
// RISC. bfloat8_b runs move whole face rows with their shared exponent (the host refuses a bfloat8_b
// join whose runs are not face-row aligned). The assemble writer (g6_concat_assemble_writer.cpp)
// stores the slots. No compute kernel: values never pass through DEST, so every copy is bit exact.
//
// Raw NoC + RISC copies: no kernel_lib helper moves element runs between L1 pages.

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"

namespace {

// mode (CT 4); mirrors ASSEMBLE_MODES in g6_concat_assemble.py.
constexpr uint32_t MODE_TILE_W = 0;      // join along the last dim, tiles
constexpr uint32_t MODE_TILE_H = 1;      // join along the second-to-last dim, tiles
constexpr uint32_t MODE_TILE_OUTER = 2;  // join along a dim left of the tile dims: whole tiles
constexpr uint32_t MODE_RM_W = 3;        // join along the last dim, row-major pages
constexpr uint32_t MODE_RM_ROWS = 4;     // join along any other dim, row-major pages

// Common runtime args; mirror ASSEMBLE_COMMON_* in g6_concat_assemble.py.
constexpr uint32_t CRTA_BLOCK_PAGES = 0;
constexpr uint32_t CRTA_OUT_W = 1;         // elements per output row (last dim)
constexpr uint32_t CRTA_OUT_H = 2;         // TILE: rows per image (second-to-last dim)
constexpr uint32_t CRTA_OUT_WT = 3;        // TILE: tiles per row of tiles; RM: pages per row
constexpr uint32_t CRTA_OUT_HT = 4;        // TILE: tile rows per image
constexpr uint32_t CRTA_OUT_PW = 5;        // RM: elements per output page
constexpr uint32_t CRTA_INNER = 6;         // TILE_OUTER / RM_ROWS: units (images / rows) right of the join dim
constexpr uint32_t CRTA_OUT_X = 7;         // TILE_OUTER / RM_ROWS: output extent of the join dim
constexpr uint32_t CRTA_GROUPS = 8;        // W modes: groups
constexpr uint32_t CRTA_CHUNK = 9;         // W modes: output elements per group
constexpr uint32_t CRTA_CLASS_ALIGN = 10;  // 4 words: page alignment of each accessor class (RM pages)

// Unique runtime args.
constexpr uint32_t RTA_START_PAGE = 0;
constexpr uint32_t RTA_NUM_PAGES = 1;
constexpr uint32_t RTA_NUM_ENTRIES = 2;
constexpr uint32_t RTA_FIRST_ENTRY = 3;
// Entry: cum (first join index of the input, per group), size (its join extent, per group),
// base address, meta = class | pw << 4 (RM: elements per source page).
constexpr uint32_t ENTRY_WORDS = 4;

constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t FACE_ELEMS = FACE_DIM * FACE_DIM;
constexpr uint32_t BFP8_EXP_BYTES = 64;  // 16 shared exponents per face, 4 faces, ahead of the mantissas

struct Entry {
    uint32_t cum;
    uint32_t size;
    uint32_t addr;
    uint32_t cls;
    uint32_t pw;
};

FORCE_INLINE uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// Byte copy between L1 addresses, at the widest word both ends and the length allow.
FORCE_INLINE void copy_bytes(uint32_t dst, uint32_t src, uint32_t n) {
    const uint32_t mix = dst | src | n;
    if ((mix & 3u) == 0) {
        auto* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
        auto* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
        for (uint32_t i = 0; i < n / 4; ++i) {
            d[i] = s[i];
        }
    } else if ((mix & 1u) == 0) {
        auto* d = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
        auto* s = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
        for (uint32_t i = 0; i < n / 2; ++i) {
            d[i] = s[i];
        }
    } else {
        auto* d = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst);
        auto* s = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
        for (uint32_t i = 0; i < n; ++i) {
            d[i] = s[i];
        }
    }
}

FORCE_INLINE uint32_t face_offset(uint32_t r, uint32_t c) {
    return ((r / FACE_DIM) * 2 + (c / FACE_DIM)) * FACE_ELEMS + (r % FACE_DIM) * FACE_DIM + (c % FACE_DIM);
}

// Copies the rectangle rows [0, nrows) x cols [0, ncols) of a tile, from (sr, sc) of the source tile
// to (dr, dc) of the destination tile; the rectangle stays inside both tiles.
template <uint32_t elem_bytes, bool is_bfp8>
FORCE_INLINE void copy_tile_rect(
    uint32_t dst, uint32_t dr, uint32_t dc, uint32_t src, uint32_t sr, uint32_t sc, uint32_t nrows, uint32_t ncols) {
    for (uint32_t r = 0; r < nrows; ++r) {
        uint32_t c = 0;
        while (c < ncols) {
            const uint32_t dcc = dc + c;
            const uint32_t scc = sc + c;
            uint32_t n = FACE_DIM - (dcc % FACE_DIM);
            const uint32_t ns = FACE_DIM - (scc % FACE_DIM);
            n = n < ns ? n : ns;
            n = n < ncols - c ? n : ncols - c;
            const uint32_t d_off = face_offset(dr + r, dcc);
            const uint32_t s_off = face_offset(sr + r, scc);
            if constexpr (is_bfp8) {
                // A face row with its shared exponent; the host keeps bfloat8_b runs face-row aligned,
                // so a short run is the valid head of a face row whose tail is padding.
                const uint32_t d_row = d_off / FACE_DIM;
                const uint32_t s_row = s_off / FACE_DIM;
                copy_bytes(dst + BFP8_EXP_BYTES + d_row * FACE_DIM, src + BFP8_EXP_BYTES + s_row * FACE_DIM, FACE_DIM);
                reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst)[d_row] =
                    reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src)[s_row];
                c += FACE_DIM - (dcc % FACE_DIM);
            } else {
                copy_bytes(dst + d_off * elem_bytes, src + s_off * elem_bytes, n * elem_bytes);
                c += n;
            }
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_output_pages = get_compile_time_arg_val(0);
    constexpr uint32_t cb_source_page = get_compile_time_arg_val(1);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t mode = get_compile_time_arg_val(4);
    constexpr bool is_bfp8 = get_compile_time_arg_val(5) != 0;
    constexpr bool zero_padding = get_compile_time_arg_val(6) != 0;
    // RM_W over column segments: page q is segment q / rows of row q % rows (out_pw = segment width).
    constexpr bool segment_major = get_compile_time_arg_val(7) != 0;
    constexpr auto class0 = TensorAccessorArgs<8>();
    constexpr auto class1 = TensorAccessorArgs<class0.next_compile_time_args_offset()>();
    constexpr auto class2 = TensorAccessorArgs<class1.next_compile_time_args_offset()>();
    constexpr auto class3 = TensorAccessorArgs<class2.next_compile_time_args_offset()>();
    constexpr bool is_tile = mode <= MODE_TILE_OUTER;

    const uint32_t start_page = get_arg_val<uint32_t>(RTA_START_PAGE);
    const uint32_t core_pages = get_arg_val<uint32_t>(RTA_NUM_PAGES);
    const uint32_t num_entries = get_arg_val<uint32_t>(RTA_NUM_ENTRIES);

    const uint32_t block_pages = get_common_arg_val<uint32_t>(CRTA_BLOCK_PAGES);
    const uint32_t out_w = get_common_arg_val<uint32_t>(CRTA_OUT_W);
    const uint32_t out_h = get_common_arg_val<uint32_t>(CRTA_OUT_H);
    const uint32_t out_wt = get_common_arg_val<uint32_t>(CRTA_OUT_WT);
    const uint32_t out_ht = get_common_arg_val<uint32_t>(CRTA_OUT_HT);
    const uint32_t out_pw = get_common_arg_val<uint32_t>(CRTA_OUT_PW);
    const uint32_t inner = get_common_arg_val<uint32_t>(CRTA_INNER);
    const uint32_t out_x = get_common_arg_val<uint32_t>(CRTA_OUT_X);
    const uint32_t groups = get_common_arg_val<uint32_t>(CRTA_GROUPS);
    const uint32_t chunk = get_common_arg_val<uint32_t>(CRTA_CHUNK);

    auto entry_at = [&](uint32_t e) -> Entry {
        const uint32_t base = RTA_FIRST_ENTRY + e * ENTRY_WORDS;
        const uint32_t meta = get_arg_val<uint32_t>(base + 3);
        return Entry{
            get_arg_val<uint32_t>(base),
            get_arg_val<uint32_t>(base + 1),
            get_arg_val<uint32_t>(base + 2),
            meta & 0xFu,
            meta >> 4};
    };
    // The entry whose join range holds index i (entries ascend in cum; this core's indices are present).
    auto find = [&](uint32_t i) -> Entry {
        uint32_t lo = 0;
        uint32_t hi = num_entries;
        while (hi - lo > 1) {
            const uint32_t mid = (lo + hi) / 2;
            if (get_arg_val<uint32_t>(RTA_FIRST_ENTRY + mid * ENTRY_WORDS) <= i) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return entry_at(lo);
    };
    // Source page bytes: tiles share the output's; a row-major page holds pw elements, aligned per class.
    auto src_page_bytes = [&](const Entry& e) -> uint32_t {
        if constexpr (is_tile) {
            return out_page_bytes;
        } else {
            const uint32_t align = get_common_arg_val<uint32_t>(CRTA_CLASS_ALIGN + e.cls);
            return div_up(e.pw * elem_bytes, align) * align;
        }
    };
    // NoC address of page `page` of entry e's tensor.
    auto src_noc_addr = [&](const Entry& e, uint32_t page) -> uint64_t {
        const uint32_t pb = src_page_bytes(e);
        switch (e.cls) {
            case 0: return TensorAccessor(class0, e.addr, pb).get_noc_addr(page);
            case 1: return TensorAccessor(class1, e.addr, pb).get_noc_addr(page);
            case 2: return TensorAccessor(class2, e.addr, pb).get_noc_addr(page);
            default: return TensorAccessor(class3, e.addr, pb).get_noc_addr(page);
        }
    };

    Noc noc;
    CircularBuffer output_slots(cb_output_pages);
    cb_reserve_back(cb_source_page, 1);
    const uint32_t staging = get_write_ptr(cb_source_page);
    // Source page now held in staging (addr, page); reloaded only when a run needs another one.
    uint32_t staged_addr = 0;
    uint32_t staged_page = 0xFFFFFFFFu;
    bool staged = false;
    auto stage = [&](const Entry& e, uint32_t page) {
        if (staged && staged_addr == e.addr && staged_page == page) {
            return;
        }
        noc_async_read(src_noc_addr(e, page), staging, src_page_bytes(e));
        noc_async_read_barrier();
        staged = true;
        staged_addr = e.addr;
        staged_page = page;
    };

    uint32_t page = start_page;
    const uint32_t num_blocks = div_up(core_pages, block_pages);
    for (uint32_t block = 0; block < num_blocks; ++block) {
        const uint32_t extent = block + 1 == num_blocks ? core_pages - block * block_pages : block_pages;
        cb_reserve_back(cb_output_pages, block_pages);
        const uint32_t slots = get_write_ptr(cb_output_pages);
        for (uint32_t j = 0; j < extent; ++j, ++page) {
            const uint32_t slot = slots + j * out_page_bytes;
            if constexpr (mode == MODE_TILE_OUTER || mode == MODE_RM_ROWS) {
                // A whole unit (image of tiles / row) of one input: the join index sits in the unit index.
                const uint32_t unit_pages = mode == MODE_TILE_OUTER ? out_ht * out_wt : out_wt;
                const uint32_t unit = page / unit_pages;
                const uint32_t in_unit = page % unit_pages;
                const uint32_t b = unit % inner;
                const uint32_t i = (unit / inner) % out_x;
                const uint32_t a = unit / (inner * out_x);
                const Entry e = find(i);
                const uint32_t src_unit = (a * e.size + (i - e.cum)) * inner + b;
                if constexpr (mode == MODE_TILE_OUTER) {
                    noc_async_read(src_noc_addr(e, src_unit * unit_pages + in_unit), slot, out_page_bytes);
                } else if (e.pw == out_pw) {
                    const uint32_t pb = src_page_bytes(e);
                    noc_async_read(
                        src_noc_addr(e, src_unit * out_wt + in_unit), slot, pb < out_page_bytes ? pb : out_page_bytes);
                } else {
                    // Source pages cut the row elsewhere: copy the page's columns run by run.
                    const uint32_t c_end = (in_unit + 1) * out_pw < out_w ? (in_unit + 1) * out_pw : out_w;
                    const uint32_t src_ppr = div_up(out_w, e.pw);
                    for (uint32_t c = in_unit * out_pw; c < c_end;) {
                        uint32_t n = e.pw - c % e.pw;
                        n = n < c_end - c ? n : c_end - c;
                        stage(e, src_unit * src_ppr + c / e.pw);
                        copy_bytes(
                            slot + (c - in_unit * out_pw) * elem_bytes,
                            staging + (c % e.pw) * elem_bytes,
                            n * elem_bytes);
                        c += n;
                    }
                }
            } else if constexpr (mode == MODE_TILE_H) {
                const uint32_t tc = page % out_wt;
                const uint32_t tr = (page / out_wt) % out_ht;
                const uint32_t o = page / (out_wt * out_ht);
                const uint32_t h_end = (tr + 1) * TILE_DIM < out_h ? (tr + 1) * TILE_DIM : out_h;
                bool zeroed = false;
                for (uint32_t h = tr * TILE_DIM; h < h_end;) {
                    const Entry e = find(h);
                    const uint32_t s = h - e.cum;
                    uint32_t n = e.cum + e.size - h;
                    n = n < h_end - h ? n : h_end - h;
                    n = n < TILE_DIM - s % TILE_DIM ? n : TILE_DIM - s % TILE_DIM;
                    const uint32_t src_page = (o * div_up(e.size, TILE_DIM) + s / TILE_DIM) * out_wt + tc;
                    const bool whole = h % TILE_DIM == 0 && s % TILE_DIM == 0 &&
                                       (n == TILE_DIM || (h + n == out_h && s + n == e.size));
                    if (whole) {
                        noc_async_read(src_noc_addr(e, src_page), slot, out_page_bytes);
                    } else {
                        if (zero_padding && !zeroed && h_end % TILE_DIM != 0) {
                            noc.async_write_zeros(output_slots, out_page_bytes, {.offset_bytes = slot - slots});
                            noc.write_zeros_l1_barrier();
                            zeroed = true;
                        }
                        stage(e, src_page);
                        copy_tile_rect<elem_bytes, is_bfp8>(
                            slot, h % TILE_DIM, 0, staging, s % TILE_DIM, 0, n, TILE_DIM);
                    }
                    h += n;
                }
            } else if constexpr (mode == MODE_TILE_W) {
                const uint32_t tc = page % out_wt;
                const uint32_t tr = (page / out_wt) % out_ht;
                const uint32_t o = page / (out_wt * out_ht);
                const uint32_t c_end = (tc + 1) * TILE_DIM < out_w ? (tc + 1) * TILE_DIM : out_w;
                bool zeroed = false;
                for (uint32_t c = tc * TILE_DIM; c < c_end;) {
                    const uint32_t g = c / chunk;
                    const uint32_t cc = c % chunk;
                    const Entry e = find(cc);
                    const uint32_t s = g * e.size + (cc - e.cum);
                    const uint32_t w_k = e.size * groups;
                    uint32_t n = e.cum + e.size - cc;
                    n = n < c_end - c ? n : c_end - c;
                    n = n < TILE_DIM - s % TILE_DIM ? n : TILE_DIM - s % TILE_DIM;
                    const uint32_t src_page = (o * out_ht + tr) * div_up(w_k, TILE_DIM) + s / TILE_DIM;
                    const bool whole =
                        c % TILE_DIM == 0 && s % TILE_DIM == 0 && (n == TILE_DIM || (c + n == out_w && s + n == w_k));
                    if (whole) {
                        noc_async_read(src_noc_addr(e, src_page), slot, out_page_bytes);
                    } else {
                        if (zero_padding && !zeroed && c_end % TILE_DIM != 0) {
                            noc.async_write_zeros(output_slots, out_page_bytes, {.offset_bytes = slot - slots});
                            noc.write_zeros_l1_barrier();
                            zeroed = true;
                        }
                        stage(e, src_page);
                        copy_tile_rect<elem_bytes, is_bfp8>(
                            slot, 0, c % TILE_DIM, staging, 0, s % TILE_DIM, TILE_DIM, n);
                    }
                    c += n;
                }
            } else {  // MODE_RM_W
                const uint32_t seg = segment_major ? page / out_h : page % out_wt;
                const uint32_t row = segment_major ? page % out_h : page / out_wt;
                const uint32_t c0 = seg * out_pw;
                const uint32_t c_end = c0 + out_pw < out_w ? c0 + out_pw : out_w;
                for (uint32_t c = c0; c < c_end;) {
                    const uint32_t g = c / chunk;
                    const uint32_t cc = c % chunk;
                    const Entry e = find(cc);
                    const uint32_t s = g * e.size + (cc - e.cum);
                    const uint32_t w_k = e.size * groups;
                    uint32_t n = e.cum + e.size - cc;
                    n = n < c_end - c ? n : c_end - c;
                    n = n < e.pw - s % e.pw ? n : e.pw - s % e.pw;
                    stage(e, row * div_up(w_k, e.pw) + s / e.pw);
                    copy_bytes(slot + (c - c0) * elem_bytes, staging + (s % e.pw) * elem_bytes, n * elem_bytes);
                    c += n;
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_output_pages, block_pages);
    }
}
