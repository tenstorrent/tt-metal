// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ops/span_mask.hpp"

#include <algorithm>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <vector>

#include "ttnn/distributed/api.hpp"

namespace ttml::ops {

SpanMask::SpanMask(
    std::span<const uint32_t> key_spans,
    uint32_t num_queries,
    uint32_t num_keys,
    ttnn::distributed::MeshDevice* device) {
    constexpr uint32_t values = metal::kRangeValuesPerRow;
    constexpr uint32_t tile = tt::constants::TILE_HEIGHT;
    TT_FATAL(
        num_queries > 0U && num_keys > 0U && num_queries % tile == 0U && num_keys % tile == 0U,
        "SpanMask: num_queries ({}) and num_keys ({}) must be positive multiples of {}",
        num_queries,
        num_keys,
        tile);
    const size_t values_per_device = static_cast<size_t>(values) * num_queries;
    const size_t num_devices = device->num_devices();
    TT_FATAL(
        key_spans.size() == values_per_device || key_spans.size() == num_devices * values_per_device,
        "SpanMask: key_spans must hold {} values for each of {} query rows, for every device or for each of {}; got {}",
        values,
        num_queries,
        num_devices,
        key_spans.size());
    for (size_t row = 0; row < key_spans.size() / values; ++row) {
        const auto r = key_spans.subspan(values * row, values);
        TT_FATAL(
            r[0] <= r[1] && r[1] <= r[2] && r[2] <= r[3] && r[3] <= num_keys,
            "SpanMask: row {}: key spans [{}, {}) [{}, {}) must be ordered, disjoint and within {} keys",
            row,
            r[0],
            r[1],
            r[2],
            r[3],
            num_keys);
    }

    const ttnn::Shape shape({1U, 1U, num_queries, num_keys});
    const tt::tt_metal::TensorSpec spec(
        shape, tt::tt_metal::TensorLayout(ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG));
    const size_t num_masks = key_spans.size() / values_per_device;
    std::vector<ttnn::Tensor> masks;
    masks.reserve(num_masks);
    for (size_t d = 0; d < num_masks; ++d) {
        const auto spans = key_spans.subspan(d * values_per_device, values_per_device);
        m_key_tile_ranges.push_back(metal::tile_ranges_from_key_spans(spans, num_queries, num_keys));
        std::vector<float> mask(static_cast<size_t>(num_queries) * num_keys, 0.0F);
        for (size_t row = 0; row < num_queries; ++row) {
            const auto r = spans.subspan(values * row, values);
            const auto begin = mask.begin() + static_cast<std::ptrdiff_t>(row * num_keys);
            std::fill(begin + r[0], begin + r[1], 1.0F);
            std::fill(begin + r[2], begin + r[3], 1.0F);
        }
        masks.push_back(ttnn::Tensor::from_vector(std::move(mask), spec));
    }
    // One mask: to_device replicates it over the mesh.
    const ttnn::Tensor host_mask =
        num_masks == 1U ? masks.front() : ttnn::distributed::from_host_shards(masks, device->shape());
    m_mask = host_mask.to_device(device, ttnn::DRAM_MEMORY_CONFIG);
}

}  // namespace ttml::ops
