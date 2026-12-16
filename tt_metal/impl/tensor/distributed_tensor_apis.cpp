// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <type_traits>
#include <vector>

#include "host_tensor_impl.hpp"
#include "mesh_tensor_impl.hpp"
#include "tensor_impl.hpp"

#include <tt-metalium/data_formats/bfloat16.hpp>
#include "impl/tensor/distributed_tensor_apis.hpp"
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/memory/buffer/host_buffer.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt_stl/span.hpp>

namespace tt::tt_metal {

// ======================================================================================
//                        Factories (explicit topology)
// ======================================================================================

HostTensor host_tensor_from_buffer_with_topology(
    DistributedHostBuffer buffer, TensorSpec spec, TensorTopology topology) {
    return HostTensor(std::move(buffer), std::move(spec), std::move(topology));
}

MeshTensor mesh_tensor_from_buffer_with_topology(
    distributed::MeshBuffer mesh_buffer, TensorSpec spec, TensorTopology topology) {
    return MeshTensor(
        std::make_shared<distributed::MeshBuffer>(std::move(mesh_buffer)), std::move(spec), std::move(topology));
}

MeshTensor allocate_mesh_tensor_on_device_with_topology(
    distributed::MeshDevice& mesh_device, TensorSpec spec, TensorTopology topology) {
    // Stop an FP8 or MX tensor on an arch without that format here, before programs that use it misbehave.
    // Use the data-format capability check, not an arch list, so that new arches stay correct.
    // Only FP8 and MX are checked: is_data_format_supported says what the compute pipeline can unpack and pack,
    // but other dtypes are still valid as plain storage (e.g. reshape's UInt32 page mapping on Quasar).
    const DataType dtype = spec.data_type();
    if (dtype == DataType::FP8_E4M3 || is_mx(dtype)) {
        TT_FATAL(
            tt::is_data_format_supported(datatype_to_dataformat_converter(dtype), mesh_device.arch()),
            "{} is not supported on arch {}",
            dtype,
            mesh_device.arch());
    }
    auto mesh_buffer = tensor_impl::allocate_device_buffer(&mesh_device, spec);
    return mesh_tensor_from_buffer_with_topology(std::move(*mesh_buffer), std::move(spec), std::move(topology));
}

// ======================================================================================
//                        Topology accessors
// ======================================================================================

const TensorTopology& get_tensor_topology(const MeshTensor& tensor) { return tensor.impl().topology(); }

const TensorTopology& get_tensor_topology(const HostTensor& tensor) { return tensor.impl().topology(); }

void update_tensor_topology(MeshTensor& tensor, TensorTopology topology) {
    tensor.impl().update_topology(std::move(topology));
}

void update_tensor_topology(HostTensor& tensor, TensorTopology topology) {
    tensor.impl().update_topology(std::move(topology));
}

// ======================================================================================
//                            Transfer classification
// ======================================================================================

bool is_uniform_write(const HostTensor& host_tensor, const distributed::MeshDevice& device) {
    const auto& device_mesh_shape = device.shape();
    const auto& host_buffer = host_tensor.buffer();

    if (host_buffer.shape() != device_mesh_shape) {
        return false;
    }

    auto all_coords = distributed::MeshCoordinateRange(device_mesh_shape);
    return std::ranges::all_of(
        all_coords, [&](const auto& coord) { return host_buffer.shard_coords().contains(coord); });
}

// ======================================================================================
//                                  Utility functions
// ======================================================================================

namespace host_buffer {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

template <typename T>
void validate_datatype(DataType dtype) {
    using BaseType = std::remove_cvref_t<T>;
    if constexpr (std::is_same_v<BaseType, uint32_t>) {
        TT_FATAL(
            dtype == DataType::UINT32 or dtype == DataType::BFLOAT8_B or dtype == DataType::BFLOAT4_B or is_mx(dtype),
            "Incorrect data type {}",
            dtype);
    } else if constexpr (std::is_same_v<BaseType, int32_t>) {
        TT_FATAL(dtype == DataType::INT32, "Incorrect data type {}", dtype);
    } else if constexpr (std::is_same_v<BaseType, int8_t>) {
        TT_FATAL(dtype == DataType::INT8, "Incorrect data type {}", dtype);
    } else if constexpr (std::is_same_v<BaseType, float>) {
        TT_FATAL(dtype == DataType::FLOAT32, "Incorrect data type {}", dtype);
    } else if constexpr (std::is_same_v<BaseType, bfloat16>) {
        TT_FATAL(dtype == DataType::BFLOAT16, "Incorrect data type {}", dtype);
    } else if constexpr (std::is_same_v<BaseType, uint16_t>) {
        TT_FATAL(dtype == DataType::UINT16, "Incorrect data type {}", dtype);
    } else if constexpr (std::is_same_v<BaseType, uint8_t>) {
        TT_FATAL(dtype == DataType::UINT8, "Incorrect data type {}", dtype);
    } else {
        static_assert(sizeof(BaseType) == 0, "Unsupported DataType");
    }
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

HostBuffer get_host_buffer(const HostTensor& tensor) {
    std::vector<HostBuffer> buffers;
    tensor.buffer().apply([&buffers](const HostBuffer& shard) { buffers.push_back(shard); });
    TT_FATAL(
        buffers.size() == 1,
        "Can't get a single buffer from host storage distributed over mesh shape {}",
        tensor.buffer().shape());
    return buffers.front();
}

template <typename T>
ttsl::Span<const T> get_as(const HostTensor& tensor) {
    CMAKE_UNIQUE_NAMESPACE::validate_datatype<T>(tensor.dtype());
    HostBuffer buffer = get_host_buffer(tensor);
    return buffer.template view_as<T>();
}

template <typename T>
ttsl::Span<T> get_as(HostTensor& tensor) {
    CMAKE_UNIQUE_NAMESPACE::validate_datatype<T>(tensor.dtype());
    HostBuffer buffer = get_host_buffer(tensor);
    return buffer.template view_as<T>();
}

// Explicit template instantiations
#define INSTANTIATE_HOST_BUFFER_FUNCTIONS(T)                         \
    template ttsl::Span<const T> get_as<T>(const HostTensor&);       \
    template ttsl::Span<const T> get_as<const T>(const HostTensor&); \
    template ttsl::Span<T> get_as<T>(HostTensor&);                   \
    template ttsl::Span<const T> get_as<const T>(HostTensor&);

INSTANTIATE_HOST_BUFFER_FUNCTIONS(uint32_t)
INSTANTIATE_HOST_BUFFER_FUNCTIONS(int32_t)
INSTANTIATE_HOST_BUFFER_FUNCTIONS(float)
INSTANTIATE_HOST_BUFFER_FUNCTIONS(bfloat16)
INSTANTIATE_HOST_BUFFER_FUNCTIONS(uint16_t)
INSTANTIATE_HOST_BUFFER_FUNCTIONS(uint8_t)
INSTANTIATE_HOST_BUFFER_FUNCTIONS(int8_t)

#undef INSTANTIATE_HOST_BUFFER_FUNCTIONS

}  // namespace host_buffer

}  // namespace tt::tt_metal
