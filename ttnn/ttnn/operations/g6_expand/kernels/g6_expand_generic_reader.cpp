// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_expand generic reader (NCRISC, NoC0) — regime RG of op_design.md (Refinement 4).
//
// Every call outside the production R1 path (any rank, dtype of 2 or 4 bytes, TILE or ROW_MAJOR,
// any expanded dims). Output pages (TILE: tiles; ROW_MAJOR: sticks) are walked in a host-permuted
// order whose innermost dims are the expanded ones (product R = `seg_len`): consecutive runs of R
// output pages ("segments") share one source page — R1's column trick, generalized. Segment g's
// source page is sum(idx[k] * src_stride[k]) over the `n_outer` outer dims (common RT args).
// Inside a page the only broadcast left is of the last two dims: bcast_h (TILE only: row 0 -> all
// 32 rows) and bcast_w (column 0 -> every column), built in place by RISC-V word stores.
//
// This core's output range [start, start + count) touches segments [start / R, (start+count-1) / R].
// Per block of up to `block` segments: reserve, issue every source read under ONE barrier, then
// build in place and push slot by slot (no build: push the block). The writer writes each slot to the segment's pages
// in its range. No helper applies: the op is pure byte movement (bit-exact).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t MAX_DIMS = 8;

template <uint32_t elem_size>
FORCE_INLINE uint32_t splat(uint32_t word) {
    if constexpr (elem_size == 2) {
        return (word & 0xFFFFu) * 0x10001u;
    } else {
        return word;
    }
}

template <uint32_t words>
FORCE_INLINE void fill_value(volatile tt_l1_ptr uint32_t* dst, uint32_t value, uint32_t rows, uint32_t row_step) {
    for (uint32_t r = 0; r < rows; ++r) {
#pragma GCC unroll 16
        for (uint32_t w = 0; w < words; ++w) {
            dst[w] = value;
        }
        dst += row_step;
    }
}

template <uint32_t words>
FORCE_INLINE void fill_row(volatile tt_l1_ptr uint32_t* src, volatile tt_l1_ptr uint32_t* dst, uint32_t rows) {
    uint32_t row[words];
#pragma GCC unroll 16
    for (uint32_t w = 0; w < words; ++w) {
        row[w] = src[w];
    }
    for (uint32_t r = 0; r < rows; ++r) {
#pragma GCC unroll 16
        for (uint32_t w = 0; w < words; ++w) {
            dst[w] = row[w];
        }
        dst += words;
    }
}

// In-place broadcast inside one 32x32 tile of [F0 F1; F2 F3] 16x16 faces.
template <uint32_t elem_size, uint32_t bcast_h, uint32_t bcast_w>
FORCE_INLINE void bcast_tile(uint32_t slot) {
    constexpr uint32_t fr_words = 16 * elem_size / 4;  // words per face row
    constexpr uint32_t face_words = 16 * fr_words;
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
    if constexpr (bcast_h && bcast_w) {
        fill_value<fr_words>(t, splat<elem_size>(t[0]), 64, fr_words);
    } else if constexpr (bcast_h) {
        for (uint32_t f = 0; f < 2; ++f) {
            volatile tt_l1_ptr uint32_t* face = t + f * face_words;
            fill_row<fr_words>(face, face + fr_words, 15);        // rows 1..15 of face f
            fill_row<fr_words>(face, face + 2 * face_words, 16);  // rows 0..15 of face f + 2
        }
    } else if constexpr (bcast_w) {
        for (uint32_t fh = 0; fh < 2; ++fh) {
            volatile tt_l1_ptr uint32_t* left = t + 2 * fh * face_words;
            for (uint32_t r = 0; r < 16; ++r, left += fr_words) {
                const uint32_t v = splat<elem_size>(left[0]);
                fill_value<fr_words>(left, v, 1, 0);
                fill_value<fr_words>(left + face_words, v, 1, 0);
            }
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_pages = get_compile_time_arg_val(0);
    constexpr uint32_t is_tile = get_compile_time_arg_val(1);
    constexpr uint32_t elem_size = get_compile_time_arg_val(2);
    constexpr uint32_t in_page_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t bcast_h = get_compile_time_arg_val(5);
    constexpr uint32_t bcast_w = get_compile_time_arg_val(6);
    constexpr uint32_t out_w = get_compile_time_arg_val(7);  // ROW_MAJOR: elements per output stick
    constexpr uint32_t block = get_compile_time_arg_val(8);  // segments per block
    constexpr uint32_t n_outer = get_compile_time_arg_val(9);
    constexpr uint32_t seg_len = get_compile_time_arg_val(10);  // R: output pages per segment
    constexpr auto input_args = TensorAccessorArgs<11>();
    static_assert(n_outer <= MAX_DIMS, "outer dims");
    static_assert(elem_size == 2 || elem_size == 4, "element size");

    // Common RT args: [input_addr, (extent, src_stride) x n_outer]
    uint32_t extent[MAX_DIMS];
    uint32_t stride[MAX_DIMS];
    for (uint32_t k = 0; k < n_outer; ++k) {
        extent[k] = get_common_arg_val<uint32_t>(1 + 2 * k);
        stride[k] = get_common_arg_val<uint32_t>(2 + 2 * k);
    }

    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }
    const auto input_accessor = TensorAccessor(input_args, input_addr, in_page_bytes);

    const uint32_t first_seg = start / seg_len;
    const uint32_t num_segs = (start + count - 1) / seg_len - first_seg + 1;

    // Multi-index of the first segment over the outer dims; src = sum(idx * stride).
    uint32_t idx[MAX_DIMS];
    uint32_t src = 0;
    {
        uint32_t rem = first_seg;
        for (int32_t k = n_outer - 1; k >= 0; --k) {
            idx[k] = rem % extent[k];
            rem /= extent[k];
            src += idx[k] * stride[k];
        }
    }

    for (uint32_t done = 0; done < num_segs;) {
        const uint32_t n = (num_segs - done) < block ? (num_segs - done) : block;
        cb_reserve_back(cb_pages, n);
        const uint32_t base = get_write_ptr(cb_pages);
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_read(input_accessor.get_noc_addr(src), base + i * slot_bytes, in_page_bytes);
            for (int32_t k = n_outer - 1; k >= 0; --k) {  // next segment (innermost outer dim first)
                src += stride[k];
                if (++idx[k] < extent[k]) {
                    break;
                }
                src -= extent[k] * stride[k];
                idx[k] = 0;
            }
        }
        noc_async_read_barrier();
        if constexpr (bcast_h || bcast_w) {
            // build + publish slot by slot, so the writer's writes overlap the remaining builds
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t slot = base + i * slot_bytes;
                if constexpr (is_tile) {
                    bcast_tile<elem_size, bcast_h, bcast_w>(slot);
                } else {
                    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
                    constexpr uint32_t words = (out_w * elem_size + 3) / 4;
                    fill_value<words>(s, splat<elem_size>(s[0]), 1, 0);
                }
                cb_push_back(cb_pages, 1);
            }
        } else {
            cb_push_back(cb_pages, n);
        }
        done += n;
    }
}
