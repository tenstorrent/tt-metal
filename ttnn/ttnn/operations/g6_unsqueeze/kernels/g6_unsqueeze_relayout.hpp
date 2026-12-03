// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_unsqueeze relayout paths (Refinement 5) — the two page re-layouts the face-row move does not cover.
// Both are pure bit moves (NoC transfers + 32-bit RISC loads/stores), any dtype whose element is 2 or 4 B.
//
// ROW_SPLIT (TILE, new axis just before the last dim): x[..., H, W] -> out[..., H, 1, W].
//   Every input row h becomes row 0 of its own output tile row. Output tile o = (bh * Wt + wt), bh = b*H + h:
//   row 0 = input tile ((b*Ht + h/32)*Wt + wt), row h%32, i.e. two face rows (cols 0-15 in face 2*(rr/16),
//   cols 16-31 in face 2*(rr/16)+1). Staging holds whole output-tile images, zeroed once over the NoC: rows
//   1..31 stay zero, row 0 is rewritten per tile (logical columns copied, columns >= W zeroed — native's
//   padding is all zeros). One whole-tile write per output tile.
//
// ELEM_SCATTER (ROW_MAJOR, new last axis): x[..., W] -> out[..., W, 1]. Output page f (one element) =
//   flat input element f = (row f / W, col f % W). Input row segments land 64 B-aligned (DRAM read
//   alignment: source and landing share their offset mod 64); each element is moved to its own aligned
//   slot (one 32-bit load + shift, one 32-bit store) and written as one element-sized page.
//
// Blocking: each RISC instance owns a contiguous unit range (tiles / elements) and walks it in blocks of
// block_units, buffer_depth staging sets (prefetch of block b+1 during the copy+write of block b when > 1).
//
// Helper deviation (raw NoC + raw RISC stores): no kernel_lib helper moves a tile row into a fresh tile
// (copy_tile_column copies columns) nor scatters elements to element-sized pages; the staging CB is private
// scratch of this RISC (no push/pop hand-off), as in g6_unsqueeze_face_move.hpp.

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

namespace g6_unsqueeze {

constexpr uint32_t RELAYOUT_ROW_SPLIT = 0;
constexpr uint32_t RELAYOUT_ELEM_SCATTER = 1;

// Copy `valid_bytes` (rounded to whole elements) of a landed row into `dst` words, zeroing the rest of `words`.
inline void copy_row_words(uint32_t src_addr, uint32_t dst_addr, uint32_t words, uint32_t valid_bytes) {
    volatile tt_l1_ptr uint32_t* src = dataflow_kernel_lib::addr_to_l1_ptr(src_addr);
    volatile tt_l1_ptr uint32_t* dst = dataflow_kernel_lib::addr_to_l1_ptr(dst_addr);
    for (uint32_t i = 0; i < words; ++i) {
        const uint32_t lo = i * 4;
        uint32_t w = 0;
        if (lo + 4 <= valid_bytes) {
            w = src[i];
        } else if (lo < valid_bytes) {
            w = src[i] & ((1u << ((valid_bytes - lo) * 8)) - 1);  // 2-byte elements: low half only
        }
        dst[i] = w;
    }
}

template <
    uint32_t block_units,
    uint32_t buffer_depth,
    uint32_t elem_bytes,
    uint32_t tile_bytes,
    uint32_t H,
    uint32_t Ht,
    uint32_t Wt,
    uint32_t W,
    uint32_t read_align,
    typename InAccessor,
    typename OutAccessor>
struct RowSplitMover {
    static constexpr uint32_t FACE_W = 16;
    static constexpr uint32_t face_row_bytes = FACE_W * elem_bytes;
    static constexpr uint32_t face_bytes = FACE_W * face_row_bytes;
    static constexpr uint32_t landing_entry_bytes = 2 * read_align;  // offset < read_align, row <= read_align
    static constexpr uint32_t images_bytes = block_units * tile_bytes;
    static constexpr uint32_t set_bytes = images_bytes + block_units * 2 * landing_entry_bytes;
    static_assert(face_row_bytes <= read_align, "a face row fits one landing entry");
    static_assert(tile_bytes % read_align == 0 && face_bytes % read_align == 0, "aligned tile images");

    const InAccessor& in;
    const OutAccessor& out;
    uint32_t stage_base;
    uint32_t start;
    uint32_t count;

    uint32_t set_base(uint32_t b) const { return stage_base + (b % buffer_depth) * set_bytes; }
    uint32_t extent(uint32_t b) const {
        const uint32_t left = count - b * block_units;
        return left < block_units ? left : block_units;
    }

    void issue_reads(uint32_t b) const {
        const uint32_t landing = set_base(b) + images_bytes;
        const uint32_t o0 = start + b * block_units;
        const uint32_t n = extent(b);
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t o = o0 + j;
            const uint32_t bh = o / Wt, wt = o % Wt;
            const uint32_t h = bh % H;
            const uint32_t in_tile = ((bh / H) * Ht + h / 32) * Wt + wt;
            const uint32_t rr = h % 32;
            for (uint32_t half = 0; half < 2; ++half) {
                if (wt * 32 + half * FACE_W >= W) {
                    continue;
                }
                const uint32_t src_off = ((rr / FACE_W) * 2 + half) * face_bytes + (rr % FACE_W) * face_row_bytes;
                const uint64_t src = in.get_noc_addr(in_tile, src_off);
                const uint32_t mis = static_cast<uint32_t>(src) & (read_align - 1);
                noc_async_read(src, landing + (j * 2 + half) * landing_entry_bytes + mis, face_row_bytes);
            }
        }
    }

    void copy_and_write(uint32_t b) const {
        const uint32_t images = set_base(b);
        const uint32_t landing = images + images_bytes;
        const uint32_t o0 = start + b * block_units;
        const uint32_t n = extent(b);
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t o = o0 + j;
            const uint32_t bh = o / Wt, wt = o % Wt;
            const uint32_t h = bh % H;
            const uint32_t in_tile = ((bh / H) * Ht + h / 32) * Wt + wt;
            const uint32_t rr = h % 32;
            const uint32_t image = images + j * tile_bytes;
            for (uint32_t half = 0; half < 2; ++half) {
                const uint32_t col = wt * 32 + half * FACE_W;
                const uint32_t valid = col >= W ? 0 : ((W - col < FACE_W ? W - col : FACE_W) * elem_bytes);
                const uint32_t src_off = ((rr / FACE_W) * 2 + half) * face_bytes + (rr % FACE_W) * face_row_bytes;
                // Same landing offset the read used.
                const uint32_t mis =
                    valid ? (static_cast<uint32_t>(in.get_noc_addr(in_tile, src_off)) & (read_align - 1)) : 0;
                copy_row_words(
                    landing + (j * 2 + half) * landing_entry_bytes + mis,
                    image + half * face_bytes,
                    face_row_bytes / 4,
                    valid);
            }
            noc_async_write(image, out.get_noc_addr(o), tile_bytes);
        }
    }

    // Expects every image zeroed (relayout_kernel_body does it once over the NoC).
    void run_blocks() const {
        const uint32_t num_blocks = (count + block_units - 1) / block_units;
        issue_reads(0);
        for (uint32_t b = 0; b < num_blocks; ++b) {
            noc_async_read_barrier();
            const bool has_next = b + 1 < num_blocks;
            if constexpr (buffer_depth > 1) {
                if (has_next) {
                    issue_reads(b + 1);
                }
            }
            if (b >= buffer_depth) {
                noc_async_writes_flushed();  // this set's images (block b - depth) have left L1
            }
            copy_and_write(b);
            if constexpr (buffer_depth == 1) {
                if (has_next) {
                    issue_reads(b + 1);
                }
            }
        }
        noc_async_write_barrier();
    }
};

template <
    uint32_t block_units,
    uint32_t buffer_depth,
    uint32_t elem_bytes,
    uint32_t out_page_bytes,
    uint32_t W,
    uint32_t read_align,
    uint32_t slot_align,
    uint32_t landing_bytes,
    typename InAccessor,
    typename OutAccessor>
struct ElemScatterMover {
    static constexpr uint32_t slots_bytes = block_units * slot_align;
    static constexpr uint32_t set_bytes = slots_bytes + landing_bytes;
    static_assert(elem_bytes == 2 || elem_bytes == 4, "2- or 4-byte elements");
    static_assert(landing_bytes % read_align == 0 && slot_align % read_align == 0, "aligned staging sets");

    const InAccessor& in;
    const OutAccessor& out;
    uint32_t stage_base;
    uint32_t start;
    uint32_t count;

    uint32_t set_base(uint32_t b) const { return stage_base + (b % buffer_depth) * set_bytes; }
    uint32_t extent(uint32_t b) const {
        const uint32_t left = count - b * block_units;
        return left < block_units ? left : block_units;
    }

    // Walks block b's row segments; read=true issues the landing reads, false moves + writes the elements.
    template <bool read>
    void walk(uint32_t b) const {
        const uint32_t slots = set_base(b);
        uint32_t cursor = slots + slots_bytes;
        uint32_t f = start + b * block_units;
        uint32_t left = extent(b);
        uint32_t k = 0;
        while (left) {
            const uint32_t row = f / W, col = f % W;
            const uint32_t m = (W - col) < left ? (W - col) : left;
            const uint64_t src = in.get_noc_addr(row, col * elem_bytes);
            const uint32_t mis = static_cast<uint32_t>(src) & (read_align - 1);
            const uint32_t span = mis + m * elem_bytes;
            if constexpr (read) {
                noc_async_read(src - mis, cursor, span);
            } else {
                for (uint32_t j = 0; j < m; ++j, ++k) {
                    const uint32_t a = cursor + mis + j * elem_bytes;
                    const uint32_t word = *dataflow_kernel_lib::addr_to_l1_ptr(a & ~3u) >> ((a & 3u) * 8);
                    const uint32_t slot = slots + k * slot_align;
                    *dataflow_kernel_lib::addr_to_l1_ptr(slot) = word;
                    noc_async_write(slot, out.get_noc_addr(f + j), elem_bytes);
                }
            }
            cursor += (span + read_align - 1) & ~(read_align - 1);
            f += m;
            left -= m;
        }
    }

    void run() const {
        if (count == 0) {
            return;
        }
        const uint32_t num_blocks = (count + block_units - 1) / block_units;
        walk<true>(0);
        for (uint32_t b = 0; b < num_blocks; ++b) {
            noc_async_read_barrier();
            const bool has_next = b + 1 < num_blocks;
            if constexpr (buffer_depth > 1) {
                if (has_next) {
                    if (b + 1 >= buffer_depth) {
                        noc_async_writes_flushed();  // landing of set (b+1)%depth is free; slots too
                    }
                    walk<true>(b + 1);
                }
            }
            if constexpr (buffer_depth == 1) {
                if (b >= 1) {
                    noc_async_writes_flushed();
                }
            }
            walk<false>(b);
            if constexpr (buffer_depth == 1) {
                if (has_next) {
                    walk<true>(b + 1);
                }
            }
        }
        noc_async_write_barrier();
    }
};

// CT args (in order):
//   0 mode, 1 block_units, 2 buffer_depth, 3 cb_stage, 4 elem_bytes, 5 in_page_bytes (aligned),
//   6 out_page_bytes (aligned), 7 H (ROW_SPLIT) / W (ELEM_SCATTER), 8 Ht, 9 Wt, 10 W (ROW_SPLIT),
//   11 read_align, 12 slot_align, 13 landing_bytes (ELEM_SCATTER), then TensorAccessorArgs(in), (out).
// Common RT args: 0 input addr, 1 output addr. Per-core RT args: 0 start unit, 1 unit count.
// A template on the mode, so the other path's branch (and its static_asserts) is discarded.
template <uint32_t mode>
inline void relayout_kernel_body_impl() {
    constexpr uint32_t block_units = get_compile_time_arg_val(1);
    constexpr uint32_t buffer_depth = get_compile_time_arg_val(2);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(3);
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t in_page_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t arg7 = get_compile_time_arg_val(7);
    constexpr uint32_t Ht = get_compile_time_arg_val(8);
    constexpr uint32_t Wt = get_compile_time_arg_val(9);
    constexpr uint32_t W_rs = get_compile_time_arg_val(10);
    constexpr uint32_t read_align = get_compile_time_arg_val(11);
    constexpr uint32_t slot_align = get_compile_time_arg_val(12);
    constexpr uint32_t landing_bytes = get_compile_time_arg_val(13);
    constexpr auto in_args = TensorAccessorArgs<14>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    const auto in = TensorAccessor(in_args, in_addr, in_page_bytes);
    const auto out = TensorAccessor(out_args, out_addr, out_page_bytes);
    const uint32_t cb_base = get_write_ptr(cb_stage);
    const uint32_t stage_base = (cb_base + read_align - 1) & ~(read_align - 1);

    if constexpr (mode == RELAYOUT_ROW_SPLIT) {
        using Mover = RowSplitMover<
            block_units,
            buffer_depth,
            elem_bytes,
            out_page_bytes,
            arg7,
            Ht,
            Wt,
            W_rs,
            read_align,
            decltype(in),
            decltype(out)>;
        static_assert(in_page_bytes == out_page_bytes, "input and output tiles match");
        if (count == 0) {
            return;
        }
        // Zero every staging image once (rows 1..31 and padding stay zero); NoC loopback, not RISC stores.
        Noc noc;
        CircularBuffer stage(cb_stage);
        for (uint32_t s = 0; s < buffer_depth; ++s) {
            noc.async_write_zeros(
                stage, Mover::images_bytes, {.offset_bytes = stage_base - cb_base + s * Mover::set_bytes});
        }
        noc.write_zeros_l1_barrier();
        const Mover mover{in, out, stage_base, start, count};
        mover.run_blocks();
    } else {
        using Mover = ElemScatterMover<
            block_units,
            buffer_depth,
            elem_bytes,
            out_page_bytes,
            arg7,
            read_align,
            slot_align,
            landing_bytes,
            decltype(in),
            decltype(out)>;
        const Mover mover{in, out, stage_base, start, count};
        mover.run();
    }
}

inline void relayout_kernel_body() { relayout_kernel_body_impl<get_compile_time_arg_val(0)>(); }

}  // namespace g6_unsqueeze
