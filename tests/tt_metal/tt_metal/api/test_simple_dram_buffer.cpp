// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/base.h>
#include <cstddef>
#include <cstdint>
#include <tt-metalium/mesh/allocator.hpp>
#include <memory>
#include <vector>

#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include <tt-metalium/mesh/mesh_device.hpp>
#include "device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include "gtest/gtest.h"
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-logger/tt-logger.hpp>
#include "tt_metal/test_utils/stimulus.hpp"
#include "tt_metal/impl/allocator/allocator.hpp"
#include "distributed/mesh_device_impl.hpp"

using namespace tt::test_utils;
using namespace tt::tt_metal;

namespace tt::test::buffer::detail {
bool SimpleDramLoopback(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, size_t local_address, size_t byte_size) {
    std::vector<uint8_t> inputs = generate_uniform_random_vector<uint8_t>(0, UINT8_MAX, byte_size);
    std::vector<uint8_t> outputs(byte_size);
    uint32_t dram_channel = mesh_device->impl().allocator_impl()->get_dram_channel_from_bank_id(0);
    slow_dispatch::WriteToDRAMChannel(*mesh_device, dram_channel, local_address, inputs);
    slow_dispatch::ReadFromDRAMChannel(*mesh_device, dram_channel, local_address, outputs);
    bool pass = (inputs == outputs);
    if (not pass) {
        log_info(tt::LogTest, "Mismatch at Channel={}, Packet Size(in Bytes)={}", dram_channel, byte_size);
    }
    return pass;
}
}  // namespace tt::test::buffer::detail

using namespace tt::test::buffer::detail;

namespace tt::tt_metal {

TEST_F(MeshDeviceFixture, TestSimpleDramBufferLo) {
    for (auto& device : this->devices_) {
        size_t lo_address = device->allocator()->get_base_allocator_addr(HalMemType::DRAM);
        ASSERT_TRUE(SimpleDramLoopback(device, lo_address, 1));
        ASSERT_TRUE(SimpleDramLoopback(device, lo_address, 2));
        ASSERT_TRUE(SimpleDramLoopback(device, lo_address, 4));
        ASSERT_TRUE(SimpleDramLoopback(device, lo_address, 8));
        ASSERT_TRUE(SimpleDramLoopback(device, lo_address, 16));
        ASSERT_TRUE(SimpleDramLoopback(device, lo_address, 32));
        ASSERT_TRUE(SimpleDramLoopback(device, lo_address, 1024));
        ASSERT_TRUE(SimpleDramLoopback(device, lo_address, 16 * 1024));
    }
}
TEST_F(MeshDeviceFixture, TestSimpleDramBufferHi) {
    for (auto& device : this->devices_) {
        size_t hi_address = device->dram_size_per_channel() - (16 * 1024);
        ASSERT_TRUE(SimpleDramLoopback(device, hi_address, 1));
        ASSERT_TRUE(SimpleDramLoopback(device, hi_address, 2));
        ASSERT_TRUE(SimpleDramLoopback(device, hi_address, 4));
        ASSERT_TRUE(SimpleDramLoopback(device, hi_address, 8));
        ASSERT_TRUE(SimpleDramLoopback(device, hi_address, 16));
        ASSERT_TRUE(SimpleDramLoopback(device, hi_address, 32));
        ASSERT_TRUE(SimpleDramLoopback(device, hi_address, 1024));
        ASSERT_TRUE(SimpleDramLoopback(device, hi_address, 16 * 1024));
    }
}

}  // namespace tt::tt_metal
