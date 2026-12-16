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
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include "device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include "gtest/gtest.h"
#include <tt-logger/tt-logger.hpp>
#include "tt_metal/test_utils/stimulus.hpp"

using namespace tt::test_utils;
using namespace tt::tt_metal;

namespace tt::test::buffer::detail {
bool SimpleL1Loopback(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, size_t local_address, size_t byte_size) {
    std::vector<uint8_t> inputs = generate_uniform_random_vector<uint8_t>(0, UINT8_MAX, byte_size);
    std::vector<uint8_t> outputs(byte_size);
    CoreCoord bank0_logical_core = mesh_device->allocator()->get_logical_core_from_bank_id(0);
    slow_dispatch::WriteToL1(*mesh_device, bank0_logical_core, local_address, inputs);
    slow_dispatch::ReadFromL1(*mesh_device, bank0_logical_core, local_address, outputs);
    bool pass = (inputs == outputs);
    if (not pass) {
        log_info(tt::LogTest, "Mismatch at Core={}, Packet Size(in Bytes)={}", bank0_logical_core.str(), byte_size);
    }
    return pass;
}
}  // namespace tt::test::buffer::detail

using namespace tt::test::buffer::detail;

namespace tt::tt_metal {

TEST_F(MeshDeviceFixture, TestSimpleL1BufferLo) {
    for (auto& device : this->devices_) {
        size_t lo_address =
            device->l1_size_per_core() - device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1);
        ASSERT_TRUE(SimpleL1Loopback(device, lo_address, 1));
        ASSERT_TRUE(SimpleL1Loopback(device, lo_address, 2));
        ASSERT_TRUE(SimpleL1Loopback(device, lo_address, 4));
        ASSERT_TRUE(SimpleL1Loopback(device, lo_address, 8));
        ASSERT_TRUE(SimpleL1Loopback(device, lo_address, 16));
        ASSERT_TRUE(SimpleL1Loopback(device, lo_address, 32));
        ASSERT_TRUE(SimpleL1Loopback(device, lo_address, 1024));
        ASSERT_TRUE(SimpleL1Loopback(device, lo_address, 16 * 1024));
    }
}
TEST_F(MeshDeviceFixture, TestSimpleL1BufferHi) {
    for (auto& device : this->devices_) {
        size_t hi_address = device->l1_size_per_core() - (16 * 1024);
        ASSERT_TRUE(SimpleL1Loopback(device, hi_address, 1));
        ASSERT_TRUE(SimpleL1Loopback(device, hi_address, 2));
        ASSERT_TRUE(SimpleL1Loopback(device, hi_address, 4));
        ASSERT_TRUE(SimpleL1Loopback(device, hi_address, 8));
        ASSERT_TRUE(SimpleL1Loopback(device, hi_address, 16));
        ASSERT_TRUE(SimpleL1Loopback(device, hi_address, 32));
        ASSERT_TRUE(SimpleL1Loopback(device, hi_address, 1024));
        ASSERT_TRUE(SimpleL1Loopback(device, hi_address, 16 * 1024));
    }
}

}  // namespace tt::tt_metal
