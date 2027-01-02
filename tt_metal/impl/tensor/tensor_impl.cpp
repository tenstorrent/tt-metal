// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/data_formats/tilize_utils.hpp>
#include <tt-metalium/memory/tensor/host_tensor.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/memory/tensor/tensor_apis.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/vocabulary/shape2d.hpp>
#include <tt-metalium/data_formats/float8.hpp>

#include "tensor_impl.hpp"
#include "tt_metal/distributed/mesh_device_view_impl.hpp"

#include <algorithm>
#include <type_traits>
#include <vector>

#include <tt_stl/span.hpp>

namespace tt::tt_metal::tensor_impl {

LocalHostShards select_local_host_shards(
    const DistributedHostBuffer& host_buffer, const distributed::MeshDevice& mesh_device) {
    LocalHostShards local;
    local.shards.reserve(host_buffer.shard_coords().size());
    const auto& view = mesh_device.get_view();
    for (const auto& coord : host_buffer.shard_coords()) {
        if (!view.impl().is_local(coord)) {
            continue;
        }
        if (auto shard = host_buffer.get_shard(coord)) {
            local.size_bytes += shard->view_bytes().size();
            local.max_shard_bytes = std::max(local.max_shard_bytes, shard->view_bytes().size());
            local.shards.push_back({.coord = coord, .buffer = std::move(*shard)});
        }
    }
    return local;
}

// ======================================================================================
//                           Data reader, writer, and initializers
// ======================================================================================

std::shared_ptr<distributed::MeshBuffer> allocate_device_buffer(
    distributed::MeshDevice* mesh_device, const TensorSpec& tensor_spec) {
    const auto& memory_config = tensor_spec.tensor_layout().get_memory_config();

    distributed::DeviceLocalBufferConfig device_local_buffer_config{
        .page_size = tensor_spec.compute_page_size_bytes(),
        .buffer_type = memory_config.buffer_type(),
        .sharding_args = tensor_spec.compute_buffer_sharding_args(),
    };

    // Use replicated buffer, which supports both working with individual shards and replicating data across all shards.
    // This is required for the time being, as TTNN has rich multi-device sharding implementation.
    const distributed::ReplicatedBufferConfig replicated_buffer_config{
        .size = tensor_spec.compute_packed_buffer_size_bytes(),
    };

    return distributed::MeshBuffer::create(replicated_buffer_config, device_local_buffer_config, mesh_device);
}

HostBuffer allocate_host_buffer(const TensorSpec& tensor_spec) {
    const size_t size_bytes = tensor_spec.compute_packed_buffer_size_bytes();
    switch (tensor_spec.data_type()) {
        case DataType::BFLOAT16: return HostBuffer(std::vector<bfloat16>(size_bytes / sizeof(bfloat16)));
        case DataType::FLOAT32: return HostBuffer(std::vector<float>(size_bytes / sizeof(float)));
        case DataType::INT8: return HostBuffer(std::vector<int8_t>(size_bytes / sizeof(int8_t)));
        case DataType::INT32: return HostBuffer(std::vector<int32_t>(size_bytes / sizeof(int32_t)));
        case DataType::FP8_E4M3: return HostBuffer(std::vector<float8_e4m3>(size_bytes / sizeof(float8_e4m3)));
        case DataType::UINT8: return HostBuffer(std::vector<uint8_t>(size_bytes / sizeof(uint8_t)));
        case DataType::UINT16: return HostBuffer(std::vector<uint16_t>(size_bytes / sizeof(uint16_t)));
        case DataType::BFLOAT4_B:
        case DataType::BFLOAT8_B:
        case DataType::MXFP8_E4M3:
        case DataType::MXFP8_E5M2:
        case DataType::MXFP6_E2M3:
        case DataType::MXFP6_E3M2:
        case DataType::MXFP4:
        case DataType::MXINT8:
        case DataType::MXINT4:
        case DataType::MXINT2:
        case DataType::UINT32: return HostBuffer(std::vector<uint32_t>(size_bytes / sizeof(uint32_t)));
        case DataType::INVALID: TT_THROW("Invalid data type");
    }
    TT_THROW("Unreachable");
}

// ======================================================================================
//     Helpers for converting between logical <-> physical data with full tensor spec
// ======================================================================================

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

// Useful information about how a shard_shape cuts a 2D shape
// - num_shards_height: Number of shards along the height (including partial last shard, if any)
// - last_shard_height: Height of last partial shard (if None, it will be same as full shard shape height)
// - num_shards_width: Number of shards along the width (including partial last shard, if any)
// - last_shard_width: Width of last partial shard (if None, it will be same as full shard shape width)
struct ShardDivisionSpec {
    size_t num_shards_height = 0;
    size_t last_shard_height = 0;
    size_t num_shards_width = 0;
    size_t last_shard_width = 0;
};

ShardDivisionSpec compute_shard_division_spec(const Shape2D& shape, const Shape2D& shard_shape) {
    const auto num_shards_height = tt::div_up(shape.height(), shard_shape.height());
    const auto last_shard_height =
        shape.height() % shard_shape.height() > 0 ? shape.height() % shard_shape.height() : shard_shape.height();
    const auto num_shards_width = tt::div_up(shape.width(), shard_shape.width());
    const auto last_shard_width =
        shape.width() % shard_shape.width() > 0 ? shape.width() % shard_shape.width() : shard_shape.width();

    return ShardDivisionSpec{num_shards_height, last_shard_height, num_shards_width, last_shard_width};
};

// TODO: Remove when we get rid of physical sharding and generalize interleaved and sharded; when we do, directly get
// from TensorLayout
std::array<Shape2D, 2> get_logical_and_physical_shard_shapes(const TensorSpec& tensor_spec) {
    const auto& logical_shape = tensor_spec.logical_shape();
    const auto& padded_shape = tensor_spec.padded_shape();

    Shape2D logical_shard_shape{logical_shape[-2], logical_shape[-1]};
    Shape2D physical_shard_shape = {padded_shape[-2], padded_shape[-1]};
    return {logical_shard_shape, physical_shard_shape};
}

using LogicalPhysicalIdxPairs = std::vector<std::pair<size_t, size_t>>;
using LogicalPhysicalMapping = std::pair<LogicalPhysicalIdxPairs, size_t>;
std::vector<LogicalPhysicalMapping> compute_logical_to_physical_shards_mapping(
    const Shape2D& logical_2d_shape,
    const Shape2D& logical_shard_shape,
    const Shape2D& physical_shard_shape,
    const size_t physical_stride) {
    const auto logical_stride = logical_2d_shape.width();

    const auto [num_shards_height, last_shard_height, num_shards_width, last_shard_width] =
        compute_shard_division_spec(logical_2d_shape, logical_shard_shape);

    std::vector<LogicalPhysicalMapping> logical_physical_mapping{};
    logical_physical_mapping.reserve(num_shards_height * num_shards_width);

    for (size_t shard_height_idx = 0; shard_height_idx < num_shards_height; shard_height_idx++) {
        for (size_t shard_width_idx = 0; shard_width_idx < num_shards_width; shard_width_idx++) {
            const auto num_shard_rows =
                shard_height_idx == num_shards_height - 1 ? last_shard_height : logical_shard_shape.height();
            const auto num_shard_cols =
                shard_width_idx == num_shards_width - 1 ? last_shard_width : logical_shard_shape.width();

            auto indices = LogicalPhysicalIdxPairs(num_shard_rows);
            const auto logical_start_idx = (shard_height_idx * logical_shard_shape.height() * logical_stride) +
                                           (shard_width_idx * logical_shard_shape.width());
            const auto physical_start_idx = (shard_height_idx * physical_shard_shape.height() * physical_stride) +
                                            (shard_width_idx * physical_shard_shape.width());
            for (size_t i = 0; i < num_shard_rows; i++) {
                indices[i] = {(i * logical_stride) + logical_start_idx, (i * physical_stride) + physical_start_idx};
            }

            logical_physical_mapping.emplace_back(indices, num_shard_cols);
        }
    }
    return logical_physical_mapping;
};

// Converts a span of logical data to row major physical data.
template <typename T>
std::vector<T> convert_to_row_major_physical_data(
    ttsl::Span<const T> logical_data, const TensorSpec& tensor_spec, T pad_value) {
    const auto& physical_shape = tensor_spec.physical_shape();
    const size_t physical_stride = physical_shape.width();
    auto [logical_shard_shape, physical_shard_shape] =
        CMAKE_UNIQUE_NAMESPACE::get_logical_and_physical_shard_shapes(tensor_spec);

    std::vector<T> row_major_physical_data(physical_shape.height() * physical_shape.width(), pad_value);

    const auto logical_physical_mapping = CMAKE_UNIQUE_NAMESPACE::compute_logical_to_physical_shards_mapping(
        tensor_spec.logical_2d_shape(), logical_shard_shape, physical_shard_shape, physical_stride);

    for (const auto& [indices, cols] : logical_physical_mapping) {
        for (const auto& [logical_idx_start, physical_idx_start] : indices) {
            for (size_t col = 0; col < cols; col++) {
                row_major_physical_data[physical_idx_start + col] = logical_data[logical_idx_start + col];
            }
        }
    }
    return row_major_physical_data;
}

// Converts a span of row major physical data to logical data.
template <typename T>
std::vector<T> convert_to_logical_data(ttsl::Span<const T> row_major_physical_data, const TensorSpec& tensor_spec) {
    const auto& logical_2d_shape = tensor_spec.logical_2d_shape();
    const size_t physical_stride = tensor_spec.physical_shape().width();
    auto [logical_shard_shape, physical_shard_shape] =
        CMAKE_UNIQUE_NAMESPACE::get_logical_and_physical_shard_shapes(tensor_spec);

    std::vector<T> logical_data(logical_2d_shape.height() * logical_2d_shape.width(), 0);

    const auto logical_physical_mapping = CMAKE_UNIQUE_NAMESPACE::compute_logical_to_physical_shards_mapping(
        logical_2d_shape, logical_shard_shape, physical_shard_shape, physical_stride);

    for (const auto& [indices, cols] : logical_physical_mapping) {
        for (const auto& [logical_idx_start, physical_idx_start] : indices) {
            for (size_t col = 0; col < cols; col++) {
                logical_data[logical_idx_start + col] = row_major_physical_data[physical_idx_start + col];
            }
        }
    }
    return logical_data;
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

template <typename T>
std::vector<T> to_tile_major_layout(const Shape2D& shape, const Tile& tile, ttsl::Span<const T> data_to_convert) {
    if (shape.width() * shape.height() == 0) {
        return std::vector<T>();
    }
    TT_FATAL(
        (shape.height() % tile.get_tile_shape()[0] == 0 && shape.width() % tile.get_tile_shape()[1] == 0),
        "Unsupported shape for tensor conversion from row-major to tile layout. The tensor shape height and width must "
        "be a multiple of tile height ({}) and width ({}), but the provided shape is {}",
        tile.get_tile_shape()[0],
        tile.get_tile_shape()[1],
        shape);

    auto tile_shape = tile.get_tile_shape();
    auto face_shape = tile.get_face_shape();
    auto transpose_within_face = tile.get_transpose_within_face();
    auto transpose_of_faces = tile.get_transpose_of_faces();

    return convert_layout(
        data_to_convert,
        shape,
        TensorLayoutType::LIN_ROW_MAJOR,
        TensorLayoutType::TILED_NFACES,
        tile_shape,
        face_shape,
        transpose_within_face,
        transpose_of_faces);
}

template <typename T>
std::vector<T> encode_tensor_data(ttsl::Span<const T> logical_data, const TensorSpec& tensor_spec, T pad_value) {
    if (logical_data.size() == 0) {
        return {};
    }

    const auto& logical_shape = tensor_spec.logical_shape();
    const auto& physical_shape = tensor_spec.physical_shape();

    TT_FATAL(
        logical_data.size() == logical_shape.volume(),
        "Logical data size {} should be same as volume indicated by logical shape {}",
        logical_data.size(),
        logical_shape);

    // If needed, convert logical data to row major physical data.
    // `row_major_physical_data_span` stores span unconditionally (cheap), while `row_major_physical_data` stores the
    // converted vector only when needed (expensive).
    std::vector<T> row_major_physical_data;
    ttsl::Span<const T> row_major_physical_data_span;
    if (tensor_spec.logical_2d_shape() != physical_shape) {
        row_major_physical_data =
            CMAKE_UNIQUE_NAMESPACE::convert_to_row_major_physical_data(logical_data, tensor_spec, pad_value);
        row_major_physical_data_span = ttsl::make_const_span(row_major_physical_data);
    } else {
        row_major_physical_data_span = logical_data;
    }

    TT_FATAL(
        row_major_physical_data_span.size() == physical_shape.height() * physical_shape.width(),
        "Physical data size {} should be same as volume indicated by physical shape {}",
        row_major_physical_data_span.size(),
        physical_shape);

    if (tensor_spec.layout() == Layout::TILE) {
        return tensor_impl::to_tile_major_layout(physical_shape, tensor_spec.tile(), row_major_physical_data_span);
    }
    if (!row_major_physical_data.empty()) {
        // If conversion to physical data was performed, return the row major physical data to avoid extra copy.
        return row_major_physical_data;
    }  // Otherwise, copy the `row_major_physical_data_span`.
    return std::vector<T>(row_major_physical_data_span.begin(), row_major_physical_data_span.end());
}

template std::vector<bfloat16> encode_tensor_data<bfloat16>(
    ttsl::Span<const bfloat16> logical_data, const TensorSpec& tensor_spec, bfloat16 pad_value);
template std::vector<float> encode_tensor_data<float>(
    ttsl::Span<const float> logical_data, const TensorSpec& tensor_spec, float pad_value);
template std::vector<int32_t> encode_tensor_data<int32_t>(
    ttsl::Span<const int32_t> logical_data, const TensorSpec& tensor_spec, int32_t pad_value);
template std::vector<int8_t> encode_tensor_data<int8_t>(
    ttsl::Span<const int8_t> logical_data, const TensorSpec& tensor_spec, int8_t pad_value);
template std::vector<uint32_t> encode_tensor_data<uint32_t>(
    ttsl::Span<const uint32_t> logical_data, const TensorSpec& tensor_spec, uint32_t pad_value);
template std::vector<uint16_t> encode_tensor_data<uint16_t>(
    ttsl::Span<const uint16_t> logical_data, const TensorSpec& tensor_spec, uint16_t pad_value);
template std::vector<uint8_t> encode_tensor_data<uint8_t>(
    ttsl::Span<const uint8_t> logical_data, const TensorSpec& tensor_spec, uint8_t pad_value);

// Referenced from tensor_apis.cpp; explicit instantiations ensure symbols survive Release --gc-sections linking.
template std::vector<bfloat16> to_tile_major_layout<bfloat16>(
    const Shape2D& shape, const Tile& tile, ttsl::Span<const bfloat16> data_to_convert);
template std::vector<float> to_tile_major_layout<float>(
    const Shape2D& shape, const Tile& tile, ttsl::Span<const float> data_to_convert);
template std::vector<int32_t> to_tile_major_layout<int32_t>(
    const Shape2D& shape, const Tile& tile, ttsl::Span<const int32_t> data_to_convert);
template std::vector<int8_t> to_tile_major_layout<int8_t>(
    const Shape2D& shape, const Tile& tile, ttsl::Span<const int8_t> data_to_convert);
template std::vector<uint32_t> to_tile_major_layout<uint32_t>(
    const Shape2D& shape, const Tile& tile, ttsl::Span<const uint32_t> data_to_convert);
template std::vector<uint16_t> to_tile_major_layout<uint16_t>(
    const Shape2D& shape, const Tile& tile, ttsl::Span<const uint16_t> data_to_convert);
template std::vector<uint8_t> to_tile_major_layout<uint8_t>(
    const Shape2D& shape, const Tile& tile, ttsl::Span<const uint8_t> data_to_convert);

template <typename T>
std::vector<T> decode_tensor_data(ttsl::Span<const T> physical_data, const TensorSpec& tensor_spec) {
    if (physical_data.size() == 0) {
        return {};
    }

    const auto& physical_shape = tensor_spec.physical_shape();
    TT_FATAL(
        physical_data.size() == physical_shape.height() * physical_shape.width(),
        "Physical data size {} should be same as volume indicated by physical shape {}",
        physical_data.size(),
        physical_shape);

    const auto& logical_2d_shape = tensor_spec.logical_2d_shape();
    const auto& logical_shape = tensor_spec.logical_shape();
    if (tensor_spec.layout() == Layout::TILE &&
        tensor_spec.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED && logical_shape.rank() >= 2 &&
        logical_shape[-2] == 1 && logical_shape[-1] == physical_shape.width() && logical_2d_shape.height() == 1 &&
        logical_2d_shape.width() == physical_shape.width() && logical_shape.volume() == physical_shape.width() &&
        physical_shape.height() == constants::TILE_HEIGHT && physical_shape.width() % constants::TILE_WIDTH == 0) {
        const auto& tile = tensor_spec.tile();
        if (tile.get_tile_shape() == std::array<uint32_t, 2>{constants::TILE_HEIGHT, constants::TILE_WIDTH} &&
            tile.get_face_shape() == std::array<uint32_t, 2>{constants::FACE_HEIGHT, constants::FACE_WIDTH} &&
            !tile.get_transpose_within_face() && !tile.get_transpose_of_faces()) {
            // Each tile contributes exactly one row: the first row in its two upper faces.
            // Append those disjoint spans in column order. No output element exists until
            // it is copied from the input, and none of the physical padding is read.
            std::vector<T> row;
            row.reserve(physical_shape.width());
            for (size_t offset = 0; offset < physical_data.size(); offset += constants::TILE_HW) {
                auto first_face = physical_data.begin() + offset;
                auto second_face = first_face + constants::FACE_HW;
                row.insert(row.end(), first_face, first_face + constants::FACE_WIDTH);
                row.insert(row.end(), second_face, second_face + constants::FACE_WIDTH);
            }
            return row;
        }
    }

    // If needed, convert physical data to row major physical data.
    // `row_major_physical_data_span` stores span unconditionally (cheap), while `row_major_physical_data` stores the
    // converted vector only when needed (expensive).
    std::vector<T> row_major_physical_data;
    ttsl::Span<const T> row_major_physical_data_span;
    if (tensor_spec.layout() == Layout::TILE) {
        row_major_physical_data = tensor_impl::to_row_major_layout(physical_shape, tensor_spec.tile(), physical_data);
        row_major_physical_data_span = ttsl::make_const_span(row_major_physical_data);
    } else {
        row_major_physical_data_span = physical_data;
    }

    // Same pattern as the above - `logical_data` is non empty only when the conversion to logical data was performed.
    std::vector<T> logical_data;
    ttsl::Span<const T> logical_data_span;
    if (logical_2d_shape != physical_shape) {
        logical_data = CMAKE_UNIQUE_NAMESPACE::convert_to_logical_data(row_major_physical_data_span, tensor_spec);
        logical_data_span = ttsl::make_const_span(logical_data);
    } else {
        logical_data_span = row_major_physical_data_span;
    }

    TT_FATAL(
        logical_data_span.size() == logical_shape.volume(),
        "Logical data size {} should be same as volume indicated by logical shape {}",
        logical_data_span.size(),
        logical_shape);

    // Check if conversion to logical data was performed, to avoid extra copy upon return.
    if (!logical_data.empty()) {
        return logical_data;
    }
    if (!row_major_physical_data.empty()) {
        return row_major_physical_data;
    }
    return std::vector<T>(logical_data_span.begin(), logical_data_span.end());
}

template std::vector<bfloat16> decode_tensor_data<bfloat16>(
    ttsl::Span<const bfloat16> physical_data, const TensorSpec& tensor_spec);
template std::vector<float> decode_tensor_data<float>(
    ttsl::Span<const float> physical_data, const TensorSpec& tensor_spec);
template std::vector<int32_t> decode_tensor_data<int32_t>(
    ttsl::Span<const int32_t> physical_data, const TensorSpec& tensor_spec);
template std::vector<int8_t> decode_tensor_data<int8_t>(
    ttsl::Span<const int8_t> physical_data, const TensorSpec& tensor_spec);
template std::vector<uint32_t> decode_tensor_data<uint32_t>(
    ttsl::Span<const uint32_t> physical_data, const TensorSpec& tensor_spec);
template std::vector<uint16_t> decode_tensor_data<uint16_t>(
    ttsl::Span<const uint16_t> physical_data, const TensorSpec& tensor_spec);
template std::vector<uint8_t> decode_tensor_data<uint8_t>(
    ttsl::Span<const uint8_t> physical_data, const TensorSpec& tensor_spec);

void validate_host_tensor_matches(const HostTensor& host_tensor, const MeshTensor& device_tensor) {
    TT_FATAL(host_tensor.logical_shape() == device_tensor.logical_shape(), "Host tensor has different shape");
    TT_FATAL(host_tensor.dtype() == device_tensor.dtype(), "Host tensor has different dtype");
    TT_FATAL(
        host_tensor.tensor_spec().page_config() == device_tensor.tensor_spec().page_config(),
        "Host tensor has different page config");
    TT_FATAL(
        host_tensor.padded_shape() == device_tensor.padded_shape(),
        "Host tensor has padded shape {}, but the device tensor has {}",
        host_tensor.padded_shape(),
        device_tensor.padded_shape());
}

HostTensor to_padding_of(const HostTensor& tensor, const TensorSpec& spec) {
    return dispatch(tensor.dtype(), [&]<typename T>() {
        if constexpr (std::is_same_v<T, bfloat8_b> || std::is_same_v<T, bfloat4_b>) {
            // Block-float data is re-encoded through float, which to_tensor_spec requires.
            return to_tensor_spec<float>(tensor, spec);
        } else if constexpr (std::is_same_v<T, float8_e4m3> || std::is_same_v<T, mx_tiles>) {
            TT_THROW("Re-padding a {} host tensor is not supported", tensor.dtype());
            return tensor;
        } else {
            return to_tensor_spec<T>(tensor, spec);
        }
    });
}

}  // namespace tt::tt_metal::tensor_impl
