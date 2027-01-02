// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>

#include "metal/common/kv_tile_ranges.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::ops {

// A block-sparse attention mask given as the keys each query row sees, the same for every batch and head: at most two
// half-open spans of keys per row, 4 values [start0, end0, start1, end1) with start0 <= end0 <= start1 <= end1. A span
// is empty when its start equals its end; a row with two empty spans is fully masked.
//
// The (1, 1, num_queries, num_keys) mask tensor and the key tiles the SDPA kernels visit are both derived from the
// spans, so they always agree. The spans may differ per device, for example for data-parallel replicas whose sequences
// are laid out differently: each device then gets its own mask and skips its own masked tiles.
//
// Building one writes the mask to the device, so build it once per step and pass it to every layer.
class SpanMask {
public:
    // `key_spans` holds 4 values per query row, for `num_queries` rows that every device uses or, in row-major mesh
    // order, for num_devices * num_queries rows. num_queries and num_keys are whole tiles.
    SpanMask(
        std::span<const uint32_t> key_spans,
        uint32_t num_queries,
        uint32_t num_keys,
        ttnn::distributed::MeshDevice* device);

    [[nodiscard]] const ttnn::Tensor& mask() const {
        return m_mask;
    }
    [[nodiscard]] const metal::DeviceTileRanges& key_tile_ranges() const {
        return m_key_tile_ranges;
    }

private:
    ttnn::Tensor m_mask;
    metal::DeviceTileRanges m_key_tile_ranges;
};

}  // namespace ttml::ops
