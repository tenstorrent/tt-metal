// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "ttnn/operations/experimental/ccl/send_recv_async/send_direct_async/send_direct_async.hpp"
#include "ttnn/operations/experimental/ccl/send_recv_async/recv_direct_async/recv_direct_async.hpp"
#include "ttnn/operations/experimental/ccl/send_recv_async/send_recv_utils.hpp"
#include "ttnn/operations/experimental/reshape/view.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/distributed/distributed_tensor.hpp"

#include "tt_metal/tt_metal/common/multi_device_fixture.hpp"
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/sockets/mesh_socket.hpp>

namespace tt::tt_metal {
namespace {

// Page sizes are chosen against the default 4352 B fabric payload: one page per packet (fp32 / uint32 tiles,
// row-major rows of 2208 B and 4352 B), two per packet (bf16 tiles, 2176 B rows) and none (4416 B rows).
struct DirectSendRecvCase {
    std::string name;
    ttnn::Shape shape;
    DataType dtype;
    Layout layout;
    BufferType buffer_type;
    uint32_t num_connections;
};

std::string case_name(const testing::TestParamInfo<DirectSendRecvCase>& info) { return info.param.name; }

const std::vector<DirectSendRecvCase>& direct_send_recv_cases() {
    static const std::vector<DirectSendRecvCase> cases = {
        {"Fp32Tile5Pages", ttnn::Shape({1, 1, 32, 160}), DataType::FLOAT32, Layout::TILE, BufferType::DRAM, 1},
        {"Fp32Tile63Pages", ttnn::Shape({1, 3, 96, 224}), DataType::FLOAT32, Layout::TILE, BufferType::DRAM, 1},
        {"Fp32Tile480Pages", ttnn::Shape({2, 3, 256, 320}), DataType::FLOAT32, Layout::TILE, BufferType::DRAM, 1},
        {"Fp32Tile63PagesTwoCores", ttnn::Shape({1, 3, 96, 224}), DataType::FLOAT32, Layout::TILE, BufferType::DRAM, 2},
        {"Fp32Tile5PagesTwoCores", ttnn::Shape({1, 1, 32, 160}), DataType::FLOAT32, Layout::TILE, BufferType::DRAM, 2},
        {"Fp32Tile1PageTwoCores", ttnn::Shape({1, 1, 32, 32}), DataType::FLOAT32, Layout::TILE, BufferType::DRAM, 2},
        {"Uint32Tile63Pages", ttnn::Shape({1, 3, 96, 224}), DataType::UINT32, Layout::TILE, BufferType::DRAM, 1},
        {"Bf16Tile63Pages", ttnn::Shape({1, 3, 96, 224}), DataType::BFLOAT16, Layout::TILE, BufferType::DRAM, 1},
        {"Fp32TileL1", ttnn::Shape({1, 3, 96, 224}), DataType::FLOAT32, Layout::TILE, BufferType::L1, 1},
        {"Fp32RowOverHalfPacket", ttnn::Shape({1, 1, 37, 552}), DataType::FLOAT32, Layout::ROW_MAJOR,
         BufferType::DRAM, 1},
        {"Fp32RowHalfPacket", ttnn::Shape({1, 1, 37, 544}), DataType::FLOAT32, Layout::ROW_MAJOR, BufferType::DRAM, 1},
        {"Fp32RowFullPacket", ttnn::Shape({1, 1, 37, 1088}), DataType::FLOAT32, Layout::ROW_MAJOR, BufferType::DRAM, 1},
        {"Fp32RowOverPacket", ttnn::Shape({1, 1, 37, 1104}), DataType::FLOAT32, Layout::ROW_MAJOR, BufferType::DRAM, 1},
    };
    return cases;
}

class FabricSendRecvDirect2x4Fixture : public MeshDevice2x4Fabric2DFixture,
                                       public testing::WithParamInterface<DirectSendRecvCase> {};

std::vector<distributed::SocketConnection> make_connections(
    const distributed::MeshShape& mesh_shape, uint32_t num_connections) {
    std::vector<distributed::SocketConnection> connections;
    for (const auto& coord : distributed::MeshCoordinateRange(mesh_shape)) {
        for (uint32_t i = 0; i < num_connections; ++i) {
            connections.emplace_back(
                distributed::MeshCoreCoord(coord, CoreCoord(i, 0)), distributed::MeshCoreCoord(coord, CoreCoord(i, 1)));
        }
    }
    return connections;
}

uint32_t min_forwarding_links(
    const distributed::MeshDevice& parent,
    const distributed::MeshDevice& src,
    const distributed::MeshDevice& dst) {
    uint32_t links = UINT32_MAX;
    for (const auto& coord : distributed::MeshCoordinateRange(src.shape())) {
        const auto indices = tt::tt_fabric::get_forwarding_link_indices(
            parent, src.get_fabric_node_id(coord), dst.get_fabric_node_id(coord));
        links = std::min(links, static_cast<uint32_t>(indices.size()));
    }
    return links;
}

template <typename T>
std::pair<ttnn::Tensor, ttnn::Tensor> send_recv_direct_and_compare(
    const std::shared_ptr<distributed::MeshDevice>& md0,
    const std::shared_ptr<distributed::MeshDevice>& md1,
    const DirectSendRecvCase& test_case,
    const distributed::MeshSocket& send_socket,
    const distributed::MeshSocket& recv_socket,
    uint32_t seed) {
    const MemoryConfig memory_config(TensorMemoryLayout::INTERLEAVED, test_case.buffer_type);
    const TensorSpec spec(
        test_case.shape, TensorLayout(test_case.dtype, PageConfig(test_case.layout), memory_config));
    const uint32_t num_elems = test_case.shape.volume();
    const ttnn::Tensor input =
        ttnn::distributed::distribute_tensor(
            ttnn::experimental::view(ttnn::arange(seed, seed + num_elems, 1, test_case.dtype), test_case.shape)
                .to_layout(test_case.layout),
            *ttnn::distributed::replicate_tensor_to_mesh_mapper(*md0),
            std::nullopt)
            .to_device(md0.get(), memory_config);
    const ttnn::Tensor output = ttnn::create_device_tensor(spec, md1.get());

    ttnn::experimental::send_direct_async(input, send_socket);
    ttnn::experimental::recv_direct_async(output, recv_socket);
    distributed::Synchronize(*md0, std::nullopt);
    distributed::Synchronize(*md1, std::nullopt);

    auto md0_composer = ttnn::distributed::concat_mesh_to_tensor_composer(*md0, /*dim=*/0);
    auto md1_composer = ttnn::distributed::concat_mesh_to_tensor_composer(*md1, /*dim=*/0);
    EXPECT_EQ(
        ttnn::distributed::aggregate_tensor(input, *md0_composer).to_vector<T>(),
        ttnn::distributed::aggregate_tensor(output, *md1_composer).to_vector<T>());
    return {input, output};
}

template <typename T>
void run_direct_case(
    const std::shared_ptr<distributed::MeshDevice>& md0,
    const std::shared_ptr<distributed::MeshDevice>& md1,
    const DirectSendRecvCase& test_case) {
    const auto& allocator = md0->allocator();
    const uint32_t alignment =
        std::max(allocator->get_alignment(BufferType::L1), allocator->get_alignment(BufferType::DRAM));
    const distributed::SocketMemoryConfig socket_mem_config(
        BufferType::L1, 2 * ttnn::send_recv_utils::handshake_page_size(alignment));
    const distributed::SocketConfig socket_config(
        make_connections(md0->shape(), test_case.num_connections), socket_mem_config);
    auto [send_socket, recv_socket] = distributed::MeshSocket::create_socket_pair(md0, md1, socket_config);
    // Earlier tensors stay allocated, so each cached run gets new input and output addresses.
    std::vector<std::pair<ttnn::Tensor, ttnn::Tensor>> kept;
    for (uint32_t seed = 0; seed < 3; ++seed) {
        kept.push_back(send_recv_direct_and_compare<T>(md0, md1, test_case, send_socket, recv_socket, seed));
    }
}

}  // namespace

TEST_P(FabricSendRecvDirect2x4Fixture, SendRecvDirectAsyncBitExact) {
    const auto& test_case = GetParam();
    auto mesh_device = get_mesh_device();
    const auto submesh_shape = distributed::MeshShape(2, 2);
    auto md0 = mesh_device->create_submesh(submesh_shape, distributed::MeshCoordinate(0, 0));
    auto md1 = mesh_device->create_submesh(submesh_shape, distributed::MeshCoordinate(0, 2));
    if (min_forwarding_links(*mesh_device, *md0, *md1) < test_case.num_connections) {
        GTEST_SKIP() << "Needs " << test_case.num_connections << " fabric links between the submeshes";
    }
    switch (test_case.dtype) {
        case DataType::FLOAT32: run_direct_case<float>(md0, md1, test_case); break;
        case DataType::UINT32: run_direct_case<uint32_t>(md0, md1, test_case); break;
        case DataType::BFLOAT16: run_direct_case<bfloat16>(md0, md1, test_case); break;
        default: GTEST_FAIL() << "Unsupported data type " << test_case.dtype;
    }
}

INSTANTIATE_TEST_SUITE_P(
    FabricSendRecvDirect2x4Tests,
    FabricSendRecvDirect2x4Fixture,
    testing::ValuesIn(direct_send_recv_cases()),
    case_name);

}  // namespace tt::tt_metal
