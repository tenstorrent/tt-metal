// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/tile_constants.h"

namespace kda {

// Packed affine summaries are [S, N, K, K+V]: transform t of slot s is transform s * N + t, stored as Kt
// consecutive rows of (Kt + Vt) tiles holding the complement form [E | B] (E = A - I), E at column 0 and B at column
// Kt.
template <uint32_t Kt, uint32_t Vt>
constexpr uint32_t summary_row_page(uint32_t transform, uint32_t row) {
    return (transform * Kt + row) * (Kt + Vt);
}

// Split [E | B] into E [Kt, Kt] and the first Vt columns of B [Kt, PackedVt].
// The destination slot is relative to the current write pointer of each buffer.
template <uint32_t Kt, uint32_t Vt, uint32_t PackedVt = Vt, typename Accessor, typename DFB>
FORCE_INLINE void read_summary_transform(
    Noc& noc, const Accessor& summaries, DFB& a, DFB& b, uint32_t transform, uint32_t slot = 0) {
    static_assert(Vt <= PackedVt);
    const uint32_t tile_bytes = a.get_entry_size();
    for (uint32_t row = 0; row < Kt; ++row) {
        const uint32_t row_page = summary_row_page<Kt, PackedVt>(transform, row);
        const uint32_t dst_row = slot * Kt + row;
        for (uint32_t column = 0; column < Kt; ++column) {
            noc.async_read(
                summaries,
                a,
                tile_bytes,
                {.page_id = row_page + column},
                {.offset_bytes = (dst_row * Kt + column) * tile_bytes});
        }
        for (uint32_t column = 0; column < Vt; ++column) {
            noc.async_read(
                summaries,
                b,
                tile_bytes,
                {.page_id = row_page + Kt + column},
                {.offset_bytes = (dst_row * Vt + column) * tile_bytes});
        }
    }
}

// Write 1.0 on the diagonal of a zeroed 32x32 tile: FP32 through 32-bit words, BF16 through 16-bit ones. A tile's
// diagonal lies in its top-left and bottom-right faces.
template <typename VolatileWords>
FORCE_INLINE void write_identity_diagonal(VolatileWords tile) {
    constexpr uint32_t one_fp32 = __builtin_bit_cast(uint32_t, 1.0F);
    constexpr auto one = sizeof(tile[0]) == sizeof(uint16_t) ? one_fp32 >> 16 : one_fp32;
    for (uint32_t row = 0; row < tt::constants::FACE_HEIGHT; ++row) {
        tile[row * tt::constants::FACE_WIDTH + row] = one;
        tile[3 * tt::constants::FACE_HW + row * tt::constants::FACE_WIDTH + row] = one;
    }
}

// One FP32 or BF16 identity tile, respectively for the affine scan or the relay's I @ B.
template <typename Word = uint32_t, typename DFB>
FORCE_INLINE void seed_identity_tile(Noc& noc, DFB& identity) {
    identity.reserve_back(1);
    noc.async_write_zeros(identity, identity.get_entry_size());
    noc.write_zeros_l1_barrier();
    write_identity_diagonal(reinterpret_cast<volatile tt_l1_ptr Word*>(identity.get_write_ptr()));
    identity.push_back(1);
}

}  // namespace kda
