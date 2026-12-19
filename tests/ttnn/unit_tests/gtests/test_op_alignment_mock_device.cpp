// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// An op on a device opened from its own MetalEnv must use that device's alignments, not those of
// the process-default context, which can be another architecture. Needs a device (or the
// simulator) for the default context.

#include <gtest/gtest.h>

#include <memory>
#include <set>
#include <string>

#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/discovery/metal_env.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/mesh/mesh_config.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include <tt-umd/types/arch.hpp>

#include "ttnn/graph/graph_query_op_constraints.hpp"
#include "ttnn/operations/data_movement/indexed_fill/indexed_fill.hpp"
#include "ttnn/tensor/tensor_spec.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/types.hpp"

namespace tt::tt_metal {
namespace {

class OpAlignmentMockDevice : public ::testing::Test {
protected:
    void SetUp() override {
        // Opens the default context first, then a mock device of the other architecture.
        const auto mock_arch = hal::get_arch() == tt::ARCH::BLACKHOLE ? tt::ARCH::WORMHOLE_B0 : tt::ARCH::BLACKHOLE;
        env_ = std::make_unique<MetalEnv>(
            MetalEnvDescriptor{.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(mock_arch, 1)});
        device_ = distributed::MeshDevice::open_mesh_device(
            *env_, distributed::MeshDeviceConfig(distributed::MeshShape{1, 1}));
        device_->disable_and_clear_program_cache();
    }
    void TearDown() override {
        device_.reset();
        env_.reset();
    }

    std::unique_ptr<MetalEnv> env_;
    std::shared_ptr<distributed::MeshDevice> device_;
};

// indexed_fill reads a DRAM input_b straight into input_a's packed 32-byte shard rows. That needs
// the rows to be a multiple of the DRAM alignment: 32 bytes on Wormhole, 64 on Blackhole.
TEST_F(OpAlignmentMockDevice, IndexedFillDramInputUsesDeviceAlignment) {
    const uint32_t dram_alignment = experimental::get_device_properties(*device_).dram_alignment();
    if (dram_alignment == hal::get_dram_alignment()) {
        GTEST_SKIP() << "The default context has the same DRAM alignment as the mock device";
    }
    constexpr uint32_t kShardWidth = 16;  // 16 bfloat16 = 32-byte shard rows
    constexpr uint32_t kNumCores = 4;

    const MemoryConfig width_sharded{
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        ShardSpec{
            CoreRangeSet{std::set<CoreRange>{CoreRange{CoreCoord{0, 0}, CoreCoord{kNumCores - 1, 0}}}},
            {2, kShardWidth},
            ShardOrientation::ROW_MAJOR}};
    const TensorSpec input_a_spec(
        ttnn::Shape({2, 1, 1, kShardWidth * kNumCores}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), width_sharded));
    const TensorSpec input_b_spec(
        ttnn::Shape({1, 1, 1, kShardWidth * kNumCores}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG));
    const TensorSpec batch_id_spec(
        ttnn::Shape({1, 1, 1, 1}),
        TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG));

    auto query = ttnn::graph::query_op_constraints(
        [](auto&&... args) { return ttnn::indexed_fill(std::forward<decltype(args)>(args)...); },
        device_.get(),
        batch_id_spec,
        input_a_spec,
        input_b_spec,
        width_sharded,
        int64_t{0});

    const uint32_t row_bytes = kShardWidth * sizeof(uint16_t);
    if (row_bytes % dram_alignment == 0) {
        EXPECT_EQ(query.status, ttnn::graph::ExecutionStatus::Success)
            << "Error: " << query.error_message.value_or("none");
    } else {
        ASSERT_EQ(query.status, ttnn::graph::ExecutionStatus::Error);
        EXPECT_NE(
            query.error_message.value_or("").find("DRAM alignment (" + std::to_string(dram_alignment) + " bytes)"),
            std::string::npos)
            << "Error: " << query.error_message.value_or("none");
    }
}

}  // namespace
}  // namespace tt::tt_metal
