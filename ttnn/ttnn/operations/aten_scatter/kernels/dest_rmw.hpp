// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter: destination-owned read-modify-write of x pieces (regime cols_dest_rmw; R2's scatter owners and R4's
// reductions reuse it).
//
// A *piece* is rows [r0, r0 + v) of one face-row half `rh` of one tile (faces 2 rh and 2 rh + 1), restricted to the
// column halves in `halves` (bit 0: the left face 2 rh, bit 1: the right face 2 rh + 1). A DRAM write is 16 B at
// least (8 bf16 elements), so an element-granular update reads the piece into L1, changes elements there with RISC-V
// copies (never the unpacker / packer: bits stay bits) and writes back exactly the bytes it read.
//
// L1 slot layout: the face pair at its natural in-pair offsets — the left face at slot + 0, the right face at
// slot + face_bytes, each row at its in-face offset (row r at r * face_row_bytes). So every L1 address is congruent to
// its DRAM source mod 64 (Blackhole's DRAM read alignment), given a 64-B aligned slot base, and a slot is
// 2 * face_bytes whatever v is.
//
// Spans: a piece is one or two NoC transfers. Both halves from row 0 are one contiguous span of face_bytes + v rows
// (the left face whole, then the right face's first v rows) when the left face's rows past v are nobody else's: v is
// the whole half, or those rows are x's padding (`tail_free`). The span then also moves the left face's rows v .. 15
// — read and written back unchanged, so they keep their bits. Otherwise each half is one transfer of v rows.

#pragma once

#include <cstdint>

namespace dest_rmw {

constexpr uint32_t LEFT_HALF = 1u;
constexpr uint32_t RIGHT_HALF = 2u;
constexpr uint32_t BOTH_HALVES = LEFT_HALF | RIGHT_HALF;

// Calls xfer(tile_offset, slot_offset, bytes) once or twice for the piece's contiguous transfers.
template <uint32_t face_bytes, uint32_t face_row_bytes, typename Xfer>
inline void for_each_piece_span(uint32_t rh, uint32_t r0, uint32_t v, uint32_t halves, bool tail_free, Xfer&& xfer) {
    constexpr uint32_t face_rows = face_bytes / face_row_bytes;
    const uint32_t pair_offset = 2 * rh * face_bytes;  // faces 2 rh, 2 rh + 1 in the tile
    const uint32_t row_offset = r0 * face_row_bytes;
    const uint32_t rows_bytes = v * face_row_bytes;
    if (halves == BOTH_HALVES && r0 == 0 && (v == face_rows || tail_free)) {
        xfer(pair_offset, 0u, face_bytes + rows_bytes);
        return;
    }
    if (halves & LEFT_HALF) {
        xfer(pair_offset + row_offset, row_offset, rows_bytes);
    }
    if (halves & RIGHT_HALF) {
        xfer(pair_offset + face_bytes + row_offset, face_bytes + row_offset, rows_bytes);
    }
}

// Read a piece of tile `page` of `acc` into the slot at `slot_l1` (barrier is the caller's).
template <uint32_t face_bytes, uint32_t face_row_bytes, typename Accessor>
inline void read_piece(
    const Accessor& acc,
    uint32_t page,
    uint32_t slot_l1,
    uint32_t rh,
    uint32_t r0,
    uint32_t v,
    uint32_t halves,
    bool tail_free) {
    for_each_piece_span<face_bytes, face_row_bytes>(
        rh, r0, v, halves, tail_free, [&](uint32_t tile_offset, uint32_t slot_offset, uint32_t bytes) {
            noc_async_read(acc.get_noc_addr(page, tile_offset), slot_l1 + slot_offset, bytes);
        });
}

// Write the same piece back from the slot (flush / barrier is the caller's).
template <uint32_t face_bytes, uint32_t face_row_bytes, typename Accessor>
inline void write_piece(
    const Accessor& acc,
    uint32_t page,
    uint32_t slot_l1,
    uint32_t rh,
    uint32_t r0,
    uint32_t v,
    uint32_t halves,
    bool tail_free) {
    for_each_piece_span<face_bytes, face_row_bytes>(
        rh, r0, v, halves, tail_free, [&](uint32_t tile_offset, uint32_t slot_offset, uint32_t bytes) {
            noc_async_write(slot_l1 + slot_offset, acc.get_noc_addr(page, tile_offset), bytes);
        });
}

// A compiler-only memory barrier: the element copies below use plain (non-volatile) L1 pointers so the compiler can
// keep values in registers and issue loads ahead of stores; these fences keep them between the NoC barrier / CB wait
// that filled the slots and the NoC writes that drain them.
inline __attribute__((always_inline)) void compiler_barrier() { asm volatile("" ::: "memory"); }

// rows x words 32-bit block copy, both sides with row stride `stride` bytes.
template <uint32_t stride>
inline void copy_block_words(uint32_t src, uint32_t dst, uint32_t words, uint32_t rows) {
    for (uint32_t row = 0; row < rows; ++row, src += stride, dst += stride) {
        const tt_l1_ptr uint32_t* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(src);
        tt_l1_ptr uint32_t* d = reinterpret_cast<tt_l1_ptr uint32_t*>(dst);
        uint32_t w = words;
        for (; w >= 4; w -= 4, s += 4, d += 4) {  // four loads in flight before the stores
            const uint32_t a0 = s[0], a1 = s[1], a2 = s[2], a3 = s[3];
            d[0] = a0;
            d[1] = a1;
            d[2] = a2;
            d[3] = a3;
        }
        for (; w; --w) {
            *d++ = *s++;
        }
    }
}

// rows x len 16-bit block copy (len 1: one column), both sides with row stride `stride` bytes.
template <uint32_t stride>
inline void copy_block_halfwords(uint32_t src, uint32_t dst, uint32_t len, uint32_t rows) {
    for (uint32_t row = 0; row < rows; ++row, src += stride, dst += stride) {
        const tt_l1_ptr uint16_t* s = reinterpret_cast<const tt_l1_ptr uint16_t*>(src);
        tt_l1_ptr uint16_t* d = reinterpret_cast<tt_l1_ptr uint16_t*>(dst);
        for (uint32_t i = 0; i < len; ++i) {
            d[i] = s[i];
        }
    }
}

// Place one run: `len` consecutive elements of `elem_bytes` in each of `rows` rows (row stride `stride` on both
// sides) from L1 `src` to L1 `dst` — RISC-V loads / stores, bits only. bf16 runs whose two sides agree mod 4 move as
// 32-bit words between at most one leading and one trailing 16-bit column.
template <uint32_t elem_bytes, uint32_t stride>
inline void place_run(uint32_t src, uint32_t dst, uint32_t len, uint32_t rows) {
    if constexpr (elem_bytes == 4) {
        copy_block_words<stride>(src, dst, len, rows);
    } else {
        static_assert(elem_bytes == 2, "x's elements are 2 or 4 bytes");
        if (((src ^ dst) & 3u) != 0) {
            copy_block_halfwords<stride>(src, dst, len, rows);
            return;
        }
        if (src & 2u) {  // a leading column up to the word boundary
            copy_block_halfwords<stride>(src, dst, 1, rows);
            src += 2;
            dst += 2;
            --len;
        }
        const uint32_t words = len >> 1;
        if (words) {
            copy_block_words<stride>(src, dst, words, rows);
        }
        if (len & 1u) {  // a trailing column
            copy_block_halfwords<stride>(src + 4 * words, dst + 4 * words, 1, rows);
        }
    }
}

}  // namespace dest_rmw
