// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/memory/buffer/distributed_host_buffer.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/memory/buffer/host_buffer.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include <tt-metalium/data_formats/float8.hpp>

#include <tt_stl/small_vector.hpp>
#include <tt_stl/span.hpp>
#include <optional>
#include <vector>

namespace tt::tt_metal {
class HostTensor;
class MeshTensor;
}  // namespace tt::tt_metal

namespace tt::tt_metal::tensor_impl {

// ======================================================================================
//                           Data reader, writer, and initializers
// ======================================================================================

// `address`: at that address on every bank instead of first fit (experimental/addressed_allocation/buffer.hpp).
std::shared_ptr<distributed::MeshBuffer> allocate_device_buffer(
    distributed::MeshDevice* mesh_device,
    const TensorSpec& tensor_spec,
    std::optional<DeviceAddr> address = std::nullopt);

HostBuffer allocate_host_buffer(const TensorSpec& tensor_spec);

struct LocalHostShard {
    distributed::MeshCoordinate coord;
    HostBuffer buffer;
};

struct LocalHostShards {
    ttsl::SmallVector<LocalHostShard> shards;
    size_t size_bytes = 0;
    size_t max_shard_bytes = 0;
};

// Host presence does not imply destination ownership on a mesh shared by multiple processes.
LocalHostShards select_local_host_shards(
    const DistributedHostBuffer& host_buffer, const distributed::MeshDevice& mesh_device);

/// Throws unless `host_tensor` has the logical shape, dtype, page config and padded shape of `device_tensor`, which a
/// write into the device tensor's buffer requires.
void validate_host_tensor_matches(const HostTensor& host_tensor, const MeshTensor& device_tensor);

/// Re-encodes `tensor` with `spec`, which has the same logical shape but other padding, such as the padding a memory
/// config adds when the tensor is written to a device.
HostTensor to_padding_of(const HostTensor& tensor, const TensorSpec& spec);

// Converts logical data into physical data based on tensor spec
// - Logical data: Flat container of row major data corresponding to some ND logical shape
// - Physical data: Flat container of physical data corresponding to tensor spec. It takes into account:
//   * Sharding: Each shard will be padded to nearest page (if needed)
//     ** This is mostly for logical sharding, since logical shards may not be aligned to page in general
//     ** For interleaved, it will be handled as a "logically sharded" tensor with same shard shard height/width
//        as the original tensor dims at -2 and -1. In the future, interleaved may be generalized as sharded.
//     ** This means padding may be inserted in the middle of logical data (if needed)
//   * Layout: Each aligned shard will be tilized (if needed)
//     ** Tilization happens after first inserting padding to align shards (if needed)
//     ** For the last shard, we only align to nearest page instead of full shard size for partial shards
//   * After conversion, size of physical data will match 2D physical size indicated by tensor_spec.physical_shape()
template <typename T>
std::vector<T> encode_tensor_data(ttsl::Span<const T> logical_data, const TensorSpec& tensor_spec, T pad_value = 0);

// Converts physical data into logical data based on tensor spec (see encode_tensor_data for details)
// - Physical data: Flat container of physical data corresponding to tensor spec
//   * Assumes that the physical data already matches tensor spec
//   * There is a bare minimum check that size of physical data matches size indicated by tensor_spec.physical_shape()
// - Logical data: Flat container of row major data corresponding to some ND logical shape
//   * To get logical data, perform the exact inverse process of encode_tensor_data
//   * Resulting data is safe to be converted to python tensors or general consumption with just a ND logical shape
template <typename T>
std::vector<T> decode_tensor_data(ttsl::Span<const T> physical_data, const TensorSpec& tensor_spec);

// ======================================================================================
//                                  Layout converters
// ======================================================================================

template <typename T>
std::vector<T> to_row_major_layout(const Shape2D& shape, const Tile& tile, ttsl::Span<const T> data_to_convert) {
    auto tile_shape = tile.get_tile_shape();
    auto face_shape = tile.get_face_shape();
    auto transpose_within_face = tile.get_transpose_within_face();
    auto transpose_of_faces = tile.get_transpose_of_faces();

    return convert_layout(
        data_to_convert,
        shape,
        TensorLayoutType::TILED_NFACES,
        TensorLayoutType::LIN_ROW_MAJOR,
        tile_shape,
        face_shape,
        transpose_within_face,
        transpose_of_faces);
}

template <typename T>
std::vector<T> to_tile_major_layout(const Shape2D& shape, const Tile& tile, ttsl::Span<const T> data_to_convert);

// Empty structs to facilitate Tensor template logic.
struct bfloat4_b {};
struct bfloat8_b {};
// One tag for all MX formats (packed MX tiles); the concrete format comes from the runtime DataType.
struct mx_tiles {};

// Utility to convert runtime DataType to compile-time constant and dispatch the function call
template <typename Func, typename... Args>
auto dispatch(DataType dtype, Func&& func, Args&&... args) {
    switch (dtype) {
        case DataType::BFLOAT16:
            return (std::forward<Func>(func)).template operator()<bfloat16>(std::forward<Args>(args)...);
        case DataType::FLOAT32:
            return (std::forward<Func>(func)).template operator()<float>(std::forward<Args>(args)...);
        case DataType::INT32:
            return (std::forward<Func>(func)).template operator()<int32_t>(std::forward<Args>(args)...);
        case DataType::INT8: return (std::forward<Func>(func)).template operator()<int8_t>(std::forward<Args>(args)...);
        case DataType::UINT32:
            return (std::forward<Func>(func)).template operator()<uint32_t>(std::forward<Args>(args)...);
        case DataType::UINT16:
            return (std::forward<Func>(func)).template operator()<uint16_t>(std::forward<Args>(args)...);
        case DataType::UINT8:
            return (std::forward<Func>(func)).template operator()<uint8_t>(std::forward<Args>(args)...);
        case DataType::BFLOAT8_B:
            return (std::forward<Func>(func)).template operator()<bfloat8_b>(std::forward<Args>(args)...);
        case DataType::BFLOAT4_B:
            return (std::forward<Func>(func)).template operator()<bfloat4_b>(std::forward<Args>(args)...);
        case DataType::FP8_E4M3:
            return (std::forward<Func>(func)).template operator()<float8_e4m3>(std::forward<Args>(args)...);
        case DataType::MXFP8_E4M3:
        case DataType::MXFP8_E5M2:
        case DataType::MXFP6_E2M3:
        case DataType::MXFP6_E3M2:
        case DataType::MXFP4:
        case DataType::MXINT8:
        case DataType::MXINT4:
        case DataType::MXINT2:
            return (std::forward<Func>(func)).template operator()<mx_tiles>(std::forward<Args>(args)...);
        default: TT_THROW("Unsupported data type");
    }
}

}  // namespace tt::tt_metal::tensor_impl
