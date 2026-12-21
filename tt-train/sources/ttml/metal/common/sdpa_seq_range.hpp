// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <tt_stl/assert.hpp>

#include "metal/common/const_utils.hpp"

namespace ttml::metal {

// Tile-row sub-range of Q and K/V processed by an SDPA forward/backward op.
// A zero tile count means "the rest of the tensor from the offset" (so the default {} covers the full tensor).
// Outputs retain the full tensor shape. Only active rows are written; preallocate to preserve other rows.
struct SDPASequenceRange {
    uint32_t q_tile_offset = 0U;
    uint32_t q_num_tiles = 0U;
    uint32_t k_tile_offset = 0U;
    uint32_t k_num_tiles = 0U;

    bool operator==(const SDPASequenceRange&) const = default;
};

struct ResolvedSDPASequenceRange {
    uint32_t St_full = 0U;
    uint32_t q_tile_offset = 0U;
    uint32_t St_active = 0U;
    uint32_t Kt_full = 0U;
    uint32_t k_tile_offset = 0U;
    uint32_t Kt_active = 0U;

    bool is_full() const {
        return q_tile_offset == 0U && St_active == St_full && k_tile_offset == 0U && Kt_active == Kt_full;
    }
};

inline ResolvedSDPASequenceRange resolve_and_validate_seq_range(
    uint32_t St_full, uint32_t Kt_full, const SDPASequenceRange& range, AttentionMaskType mask_type) {
    TT_FATAL(
        range.q_tile_offset < St_full,
        "SDPA q_tile_offset ({}) must be < query sequence tiles ({})",
        range.q_tile_offset,
        St_full);
    TT_FATAL(
        range.k_tile_offset < Kt_full,
        "SDPA k_tile_offset ({}) must be < key sequence tiles ({})",
        range.k_tile_offset,
        Kt_full);

    const uint32_t St_active = range.q_num_tiles == 0U ? (St_full - range.q_tile_offset) : range.q_num_tiles;
    const uint32_t Kt_active = range.k_num_tiles == 0U ? (Kt_full - range.k_tile_offset) : range.k_num_tiles;

    TT_FATAL(
        St_active <= St_full - range.q_tile_offset,
        "SDPA query offset {} and length {} exceed query sequence tiles ({})",
        range.q_tile_offset,
        St_active,
        St_full);
    TT_FATAL(
        Kt_active <= Kt_full - range.k_tile_offset,
        "SDPA key offset {} and length {} exceed key sequence tiles ({})",
        range.k_tile_offset,
        Kt_active,
        Kt_full);

    const ResolvedSDPASequenceRange resolved{
        .St_full = St_full,
        .q_tile_offset = range.q_tile_offset,
        .St_active = St_active,
        .Kt_full = Kt_full,
        .k_tile_offset = range.k_tile_offset,
        .Kt_active = Kt_active};
    TT_FATAL(
        resolved.is_full() || mask_type == AttentionMaskType::None,
        "SDPA sequence sub-ranges are only supported with AttentionMaskType::None, got mask_type={}",
        static_cast<int>(mask_type));
    return resolved;
}

}  // namespace ttml::metal
