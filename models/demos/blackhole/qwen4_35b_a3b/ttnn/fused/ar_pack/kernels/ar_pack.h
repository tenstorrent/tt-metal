// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Packed all-reduce payload of the Qwen4 decode step (see ar_pack/__init__.py): the [32, 2048] partial of B live users
// (B in {2, 4, 8, 16}) as a [32, 64 B] bf16 TILE tensor (2 B tiles).  Element (user u, hidden h) sits in packed row
// R = (h >> 4) * B + u of 16 elements (column h & 15): row R is row (R & 15) of face (R >> 4), face F is face (F & 3)
// of tile (F >> 2).  One hidden tile g of the consumer (hidden 32 g .. 32 g + 31) is two face halves (groups 2 g, 2 g +
// 1) and each is B contiguous 32 B rows of ONE packed face, and the destination (rows 0 .. B - 1 of face 0 / 1 of a
// normal tile) is contiguous too: a tile is moved as 2 transactions of 32 B each, the rows B .. 31 of the consumer tile
// are zeroed. Every offset and length is a multiple of 64 B (B >= 2).

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

namespace ar_pack {

constexpr uint32_t FACE_BYTES = 512;
constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t ROW_BYTES = 32;  // one face row: 16 bf16

// Page (packed tile) and byte offset inside it of the B rows of group q = 2 g + f.
template <uint32_t B>
FORCE_INLINE void group(uint32_t g, uint32_t f, uint32_t& page, uint32_t& offset) {
    const uint32_t first_row = (2 * g + f) * B;
    const uint32_t face = first_row >> 4;
    page = face >> 2;
    offset = (face & 3) * FACE_BYTES + (first_row & 15) * ROW_BYTES;
}

// Consumer: hidden tile g of the packed payload -> tile at `dst_offset` bytes of `dst` (rows 0 .. B - 1 = the users,
// the other rows zero).  Asynchronous: the caller's read barrier covers it (on Wormhole / Blackhole the zeroing is a
// NoC loopback read).
template <uint32_t B, typename Packed, typename Dst>
FORCE_INLINE void gather_tile(const Noc& noc, const Packed& packed, Dst& dst, uint32_t dst_offset, uint32_t g) {
    constexpr uint32_t bytes = B * ROW_BYTES;
    for (uint32_t f = 0; f < 2; ++f) {
        uint32_t page, offset;
        group<B>(g, f, page, offset);
        noc.async_read(
            packed,
            dst,
            bytes,
            {.page_id = page, .offset_bytes = offset},
            {.offset_bytes = dst_offset + f * FACE_BYTES});
    }
    if constexpr (B < 16) {  // rows B .. 15 of faces 0 and 1
        constexpr uint32_t tail = FACE_BYTES - bytes;
        noc.async_write_zeros(dst, tail, {.offset_bytes = dst_offset + bytes});
        noc.async_write_zeros(dst, tail, {.offset_bytes = dst_offset + FACE_BYTES + bytes});
    }
    noc.async_write_zeros(dst, 2 * FACE_BYTES, {.offset_bytes = dst_offset + 2 * FACE_BYTES});  // faces 2 and 3
}

// Producer: face halves 0 and 1 (rows 0 .. B - 1) of the tile at `src_offset` bytes of `src` -> the packed payload.
template <uint32_t B, typename Src, typename Packed>
FORCE_INLINE void scatter_tile(const Noc& noc, Src& src, uint32_t src_offset, const Packed& packed, uint32_t g) {
    constexpr uint32_t bytes = B * ROW_BYTES;
    for (uint32_t f = 0; f < 2; ++f) {
        uint32_t page, offset;
        group<B>(g, f, page, offset);
        noc.async_write(
            src,
            packed,
            bytes,
            {.offset_bytes = src_offset + f * FACE_BYTES},
            {.page_id = page, .offset_bytes = offset});
    }
}

}  // namespace ar_pack
