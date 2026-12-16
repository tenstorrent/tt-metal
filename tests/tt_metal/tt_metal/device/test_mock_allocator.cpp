// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Pure-metal unit tests for the mock-device allocator.
// Drives allocations via MeshBuffer::create — no dependency on the TTNN layer.

#include <gtest/gtest.h>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/discovery/metal_env.hpp>
#include "tt_metal/impl/device/mock_device.hpp"
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/mesh_config.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>

#include <tt-umd/types/arch.hpp>

namespace tt::tt_metal {

// ============================================================================
// MockAllocatorTest — single mock device fixture, one instance per arch
// ============================================================================

class MockAllocatorTest : public ::testing::TestWithParam<tt::ARCH> {
protected:
    std::unique_ptr<MetalEnv> mock_env_;
    std::shared_ptr<distributed::MeshDevice> mock_device_;

    void SetUp() override {
        mock_env_ = std::make_unique<MetalEnv>(
            MetalEnvDescriptor{.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(GetParam(), 1)});
        auto mesh_shape = mock_env_->get_system_mesh().shape();
        mock_device_ = distributed::MeshDevice::open_mesh_device(*mock_env_, distributed::MeshDeviceConfig(mesh_shape));
        ASSERT_GT(mock_device_->num_devices(), 0u);
    }

    void TearDown() override {
        mock_device_.reset();
        mock_env_.reset();
    }
};

TEST_P(MockAllocatorTest, CPU_MockDeviceCreationAndQueries) {
    const auto props = mock_env_->get_device_properties();
    EXPECT_EQ(props.arch(), GetParam());
    EXPECT_GT(props.node_local_mem_size(), 0u);
    EXPECT_GT(props.dram_alignment(), 0u);
    EXPECT_GT(props.node_local_mem_alignment(), 0u);
    EXPECT_EQ(mock_device_->num_devices(), 1u);
}

TEST_P(MockAllocatorTest, CPU_BufferAllocationOnMockDevice) {
    constexpr size_t page_size = 4096;
    constexpr size_t buffer_size = page_size * 12;
    distributed::DeviceLocalBufferConfig local_config{.page_size = buffer_size, .buffer_type = BufferType::L1};
    distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};
    auto buffer = distributed::MeshBuffer::create(buffer_config, local_config, mock_device_.get());
    EXPECT_GT(buffer->address(), 0u);
    EXPECT_TRUE(buffer->is_allocated());
    buffer->deallocate();
    EXPECT_FALSE(buffer->is_allocated());
}

INSTANTIATE_TEST_SUITE_P(
    MockArch,
    MockAllocatorTest,
    ::testing::Values(tt::ARCH::WORMHOLE_B0, tt::ARCH::BLACKHOLE, tt::ARCH::QUASAR),
    ::testing::PrintToStringParamName());

}  // namespace tt::tt_metal
