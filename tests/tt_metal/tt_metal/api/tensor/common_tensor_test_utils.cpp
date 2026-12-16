// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common_tensor_test_utils.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/memory/tensor/tensor_apis.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include "tt_metal/impl/tensor/topology/tensor_topology.hpp"
#include <tt_metal/impl/tensor/spec/layout/tensor_layout_impl.hpp>
#include "impl/tensor/mesh_tensor_impl.hpp"

namespace test_utils {

std::string dtype_param_name(const ::testing::TestParamInfo<tt::tt_metal::DataType>& info) {
    // DataType prints as "DataType::MXFP8_E4M3", and gtest names allow only alphanumerics and '_'.
    const std::string name = fmt::format("{}", info.param);
    return name.substr(name.rfind(':') + 1);
}

void test_tensor_on_device(
    const tt::tt_metal::Shape& input_shape,
    const tt::tt_metal::TensorLayout& layout,
    tt::tt_metal::distributed::MeshDevice& device) {
    using namespace tt::tt_metal;

    const auto input_buf_size = layout.impl().compute_packed_buffer_size_bytes(input_shape);

    std::vector<std::byte> host_data(input_buf_size);
    std::vector<std::byte> readback_data(input_buf_size);

    constexpr int random_prime_number = 4051;
    for (size_t i = 0; i < input_buf_size; i++) {
        host_data[i] = static_cast<std::byte>(i % random_prime_number);
    }

    auto tensor = MeshTensor::allocate_on_device(device, TensorSpec(input_shape, layout));

    auto& cq = device.mesh_command_queue(0);
    const auto coord = *distributed::MeshCoordinateRange(device.shape()).begin();
    const auto& mesh_buffer = tensor.impl().raw_mesh_buffer();
    cq.enqueue_write_shards(
        mesh_buffer, {distributed::ShardDataTransfer{coord}.host_data(host_data.data())}, /*blocking=*/false);
    cq.enqueue_read_shards(
        {distributed::ShardDataTransfer{coord}.host_data(readback_data.data())}, mesh_buffer, /*blocking=*/true);

    auto it = std::mismatch(host_data.begin(), host_data.end(), readback_data.begin());
    if (it.first != host_data.end()) {
        const size_t i = static_cast<size_t>(it.first - host_data.begin());
        EXPECT_EQ(*it.first, *it.second) << "First mismatch at index " << i;
    }

    EXPECT_EQ(tensor.padded_shape(), layout.impl().compute_padded_shape(input_shape));
}

void test_tensor_on_device(const tt::tt_metal::Shape& input_shape, const tt::tt_metal::TensorLayout& layout) {
    auto device = tt::tt_metal::distributed::MeshDevice::create_unit_mesh(0);
    test_tensor_on_device(input_shape, layout, *device);
}

}  // namespace test_utils
