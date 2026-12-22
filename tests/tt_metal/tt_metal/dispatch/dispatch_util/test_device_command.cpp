// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include "tt_metal/impl/dispatch/vector_aligned.hpp"
#include <utility>
#include <vector>

#include <tt_stl/span.hpp>
#include "impl/context/metal_context.hpp"
#include "tt_metal/impl/dispatch/device_command.hpp"
#include "tt_metal/impl/dispatch/device_command_calculator.hpp"
#include "tt_metal/impl/dispatch/kernels/cq_commands.hpp"

namespace tt::tt_metal {

// These are host-only command-layout checks, but they link into unit_tests_dispatch which runs against
// hardware, so resolving the global MetalContext here is an acceptable single documented bridge.
class DeviceCommandTest : public ::testing::Test {
protected:
    MetalContext& ctx_ = MetalContext::instance();
    static constexpr DeviceAddr high_address = 0x3'0000'0040;
};

TEST_F(DeviceCommandTest, CPU_CommandAddressLimits) {
    EXPECT_EQ(encode_addr_16B(0), 0u);
    EXPECT_EQ(encode_addr_16B(high_address), 0x3000'0004u);
    EXPECT_EQ(encode_addr_16B(0xF'FFFF'FFE0), 0xFFFF'FFFEu);
    EXPECT_EQ(decode_addr_16B(0xFFFF'FFFEu), 0xF'FFFF'FFE0);
    EXPECT_THROW(encode_addr_16B(high_address | 8), std::runtime_error);
    EXPECT_THROW(encode_addr_16B(0xF'FFFF'FFF0), std::runtime_error);
}

TEST_F(DeviceCommandTest, CPU_PrefetchAddressesAbove4GB) {
    {
        DeviceCommandCalculator calculator(ctx_);
        calculator.add_prefetch_relay_paged();
        HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
        command.add_prefetch_relay_paged(true, 0, high_address, 64, 1, 0);
        const CQPrefetchCmd* prefetch = static_cast<const CQPrefetchCmd*>(command.data());
        EXPECT_EQ(decode_addr_16B(prefetch->relay_paged.base_addr_16B), high_address);
    }
    {
        DeviceCommandCalculator calculator(ctx_);
        calculator.add_prefetch_relay_paged_packed(1);
        HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
        std::vector<CQPrefetchRelayPagedPackedSubCmd> sub_commands(1);
        sub_commands[0].base_addr_16B = encode_addr_16B(high_address);
        command.add_prefetch_relay_paged_packed(0, sub_commands, 1);
        const CQPrefetchCmd* prefetch = static_cast<const CQPrefetchCmd*>(command.data());
        const CQPrefetchRelayPagedPackedSubCmd* packed =
            reinterpret_cast<const CQPrefetchRelayPagedPackedSubCmd*>(prefetch + 1);
        EXPECT_EQ(decode_addr_16B(packed->base_addr_16B), high_address);
    }
    {
        DeviceCommandCalculator calculator(ctx_);
        calculator.add_prefetch_exec_buf();
        HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
        command.add_prefetch_exec_buf(high_address, 6, 1);
        const CQPrefetchCmd* prefetch = static_cast<const CQPrefetchCmd*>(command.data());
        EXPECT_EQ(decode_addr_16B(prefetch->exec_buf.base_addr_16B), high_address);
    }
    {
        DeviceCommandCalculator calculator(ctx_);
        calculator.add_prefetch_paged_to_ringbuffer();
        HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
        CQPrefetchPagedToRingbufferCmd ringbuffer{};
        ringbuffer.base_addr_16B = encode_addr_16B(high_address);
        command.add_prefetch_paged_to_ringbuffer(ringbuffer);
        const CQPrefetchCmd* prefetch = static_cast<const CQPrefetchCmd*>(command.data());
        EXPECT_EQ(decode_addr_16B(prefetch->paged_to_ringbuffer.base_addr_16B), high_address);
    }
}

TEST_F(DeviceCommandTest, CPU_PagedWriteAddressesAbove4GB) {
    {
        DeviceCommandCalculator calculator(ctx_);
        calculator.add_dispatch_write_paged<false>(64, 1);
        calculator.add_alignment();
        HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
        command.add_dispatch_write_paged<false>(false, 1, 0, high_address, 64, 1);
        const CQPrefetchCmd* prefetch = static_cast<const CQPrefetchCmd*>(command.data());
        const CQDispatchCmd* dispatch = reinterpret_cast<const CQDispatchCmd*>(prefetch + 1);
        EXPECT_EQ(decode_addr_16B(dispatch->write_paged.base_addr_16B), high_address);
    }
    {
        uint32_t data[4] = {};
        DeviceCommandCalculator calculator(ctx_);
        calculator.add_dispatch_write_paged_with_custom_inline_size(64, 1, sizeof(data));
        HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
        command.add_dispatch_write_paged_with_custom_inline_size(true, 1, 0, high_address, 64, 1, sizeof(data), data);
        const CQPrefetchCmd* prefetch = static_cast<const CQPrefetchCmd*>(command.data());
        const CQDispatchCmd* dispatch = reinterpret_cast<const CQDispatchCmd*>(prefetch + 1);
        EXPECT_EQ(decode_addr_16B(dispatch->write_paged.base_addr_16B), high_address);
    }
}

TEST_F(DeviceCommandTest, CPU_LargeUnicastAddressAndDiscard) {
    DeviceCommandCalculator calculator(ctx_);
    calculator.add_dispatch_write_packed_large_unicast(2);
    HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
    std::vector<CQDispatchWritePackedLargeUnicastSubCmd> sub_commands(2);
    sub_commands[0].addr_16B = encode_addr_16B(high_address);
    sub_commands[1].addr_16B = CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_UNICAST_ADDR_DISCARD;
    command.add_dispatch_write_packed_large_unicast(0, 16, 2, sub_commands);
    const CQPrefetchCmd* prefetch = static_cast<const CQPrefetchCmd*>(command.data());
    const CQDispatchCmd* dispatch = reinterpret_cast<const CQDispatchCmd*>(prefetch + 1);
    const CQDispatchWritePackedLargeUnicastSubCmd* unicast =
        reinterpret_cast<const CQDispatchWritePackedLargeUnicastSubCmd*>(dispatch + 1);
    EXPECT_EQ(decode_addr_16B(unicast[0].addr_16B), high_address);
    EXPECT_EQ(unicast[1].addr_16B, 0xFFFF'FFFFu);
}

TEST_F(DeviceCommandTest, CPU_AddDispatchWait) {
    DeviceCommandCalculator calculator(ctx_);
    calculator.add_dispatch_wait();

    HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
    command.add_dispatch_wait(0, 0, 0, 0);
    EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
}

TEST_F(DeviceCommandTest, CPU_AddDispatchWaitWithPrefetchStall) {
    DeviceCommandCalculator calculator(ctx_);
    calculator.add_dispatch_wait_with_prefetch_stall();

    HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
    command.add_dispatch_wait_with_prefetch_stall(0, 0, 0, 0);
    EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
}

TEST_F(DeviceCommandTest, CPU_AddPrefetchRelayLinear) {
    DeviceCommandCalculator calculator(ctx_);
    calculator.add_prefetch_relay_linear();

    HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
    command.add_prefetch_relay_linear(0, 0, 0);
    EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
}

TEST_F(DeviceCommandTest, CPU_AddData) {
    DeviceCommandCalculator calculator(ctx_);
    calculator.add_data(32);

    HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
    uint32_t data[1] = {};
    command.add_data(data, 4, 32);
    EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
}

TEST_F(DeviceCommandTest, CPU_AddDispatchWriteLinear) {
    {
        DeviceCommandCalculator calculator(ctx_);
        calculator.add_dispatch_write_linear<false, false>(5);

        HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
        command.add_dispatch_write_linear<false, false>(0, 0, 0, 5);
        EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
    }
    {
        DeviceCommandCalculator calculator(ctx_);
        calculator.add_dispatch_write_linear<true, true>(5);

        HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
        uint32_t data[2] = {};
        command.add_dispatch_write_linear<true, true>(0, 0, 0, 5, data);
        EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
    }
    {
        DeviceCommandCalculator calculator(ctx_);
        calculator.add_dispatch_write_linear<true, false>(5);

        HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
        command.add_dispatch_write_linear<true, false>(0, 0, 0, 5);
        EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
    }
    {
        DeviceCommandCalculator calculator(ctx_);
        calculator.add_dispatch_write_linear<false, true>(5);

        HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
        uint32_t data[2] = {};
        command.add_dispatch_write_linear<false, true>(0, 0, 0, 5, data);
        EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
    }
}

TEST_F(DeviceCommandTest, CPU_AddDispatchGoSignalMcast) {
    DeviceCommandCalculator calculator(ctx_);
    calculator.add_dispatch_go_signal_mcast();

    HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
    command.add_dispatch_go_signal_mcast(0, 0, 0, 0, 0, DispatcherSelect::DISPATCH_MASTER);
    EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
}

TEST_F(DeviceCommandTest, CPU_AddNotifyDispatchSGoSignalCmd) {
    DeviceCommandCalculator calculator(ctx_);
    calculator.add_notify_dispatch_s_go_signal_cmd();

    HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
    command.add_notify_dispatch_s_go_signal_cmd(0, 0);
    EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
}

TEST_F(DeviceCommandTest, CPU_AddDispatchSetNumWorkerSems) {
    DeviceCommandCalculator calculator(ctx_);
    calculator.add_dispatch_set_num_worker_sems();

    HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
    command.add_dispatch_set_num_worker_sems(0, DispatcherSelect::DISPATCH_MASTER);
    EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
}

TEST_F(DeviceCommandTest, CPU_AddDispatchSetSubDeviceWorkerCounts) {
    constexpr uint32_t num_sub_devices = 3;
    std::array<uint32_t, num_sub_devices> workers_per_sub_device = {4, 7, 2};

    DeviceCommandCalculator calculator(ctx_);
    calculator.add_dispatch_set_sub_device_worker_counts(num_sub_devices);

    HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
    command.add_dispatch_set_sub_device_worker_counts(
        ttsl::Span<const uint32_t>(workers_per_sub_device.data(), workers_per_sub_device.size()),
        DispatcherSelect::DISPATCH_MASTER);
    EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
}

TEST_F(DeviceCommandTest, CPU_AddDispatchSetWriteOffsets) {
    DeviceCommandCalculator calculator(ctx_);
    calculator.add_dispatch_set_write_offsets(CQ_DISPATCH_MAX_WRITE_OFFSETS);

    HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
    std::vector<uint32_t> offsets(CQ_DISPATCH_MAX_WRITE_OFFSETS, 0);
    command.add_dispatch_set_write_offsets(offsets);
    EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
}

TEST_F(DeviceCommandTest, CPU_AddDispatchTerminate) {
    DeviceCommandCalculator calculator(ctx_);
    calculator.add_dispatch_terminate();

    HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
    command.add_dispatch_terminate();
    EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
}

TEST_F(DeviceCommandTest, CPU_AddDispatchWritePaged) {
    {
        DeviceCommandCalculator calculator(ctx_);
        calculator.add_dispatch_write_paged<false>(1, 5);
        // Do PCIE alignment for out-of-line data
        calculator.add_alignment();
        HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
        command.add_dispatch_write_paged<false>(false, 0, 0, 0, 1, 5);
        command.align_write_offset();
        EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
    }
    {
        DeviceCommandCalculator calculator(ctx_);
        calculator.add_dispatch_write_paged<true>(1, 5);

        HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
        uint32_t data[2] = {};
        command.add_dispatch_write_paged<true>(false, 0, 0, 0, 1, 5, data);
        EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
    }
}

TEST_F(DeviceCommandTest, CPU_AddPrefetchRelayPaged) {
    DeviceCommandCalculator calculator(ctx_);
    calculator.add_prefetch_relay_paged();

    HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
    command.add_prefetch_relay_paged(0, 0, 0, 0, 0, 0);
    EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
}

TEST_F(DeviceCommandTest, CPU_AddPrefetchRelayPagedPacked) {
    DeviceCommandCalculator calculator(ctx_);
    calculator.add_prefetch_relay_paged_packed(1);

    HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
    std::vector<CQPrefetchRelayPagedPackedSubCmd> sub_cmds(1);
    command.add_prefetch_relay_paged_packed(0, sub_cmds, 1);
    EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
}

template <typename T>
class WritePackedCommandTest : public ::testing::Test {
protected:
    MetalContext& ctx_ = MetalContext::instance();
};

using TestTypes = testing::Types<CQDispatchWritePackedMulticastSubCmd, CQDispatchWritePackedUnicastSubCmd>;
TYPED_TEST_SUITE(WritePackedCommandTest, TestTypes);

TYPED_TEST(WritePackedCommandTest, CPU_AddDispatchWritePacked) {
    {
        DeviceCommandCalculator calculator(this->ctx_);
        calculator.add_dispatch_write_packed<TypeParam>(2, 5, 100, /*no_stride*/ false);

        HostMemDeviceCommand command(this->ctx_, calculator.write_offset_bytes());
        std::vector<TypeParam> sub_cmds(2);
        uint32_t data[1] = {};
        std::vector<std::pair<const void*, uint32_t>> data_collection{{data, 4}, {data, 4}};
        command.add_dispatch_write_packed<TypeParam>(0, 2, 0, 5, 0, sub_cmds, data_collection, 100, 0, false);
        EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
    }
    {
        DeviceCommandCalculator calculator(this->ctx_);
        calculator.add_dispatch_write_packed<TypeParam>(2, 5, 100, /*no_stride*/ true);

        HostMemDeviceCommand command(this->ctx_, calculator.write_offset_bytes());
        std::vector<TypeParam> sub_cmds(2);
        uint32_t data[1] = {};
        std::vector<std::pair<const void*, uint32_t>> data_collection{{data, 4}};
        command.add_dispatch_write_packed<TypeParam>(0, 2, 0, 5, 0, sub_cmds, data_collection, 100, 0, true);
        EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
    }
}

TEST_F(DeviceCommandTest, CPU_AddDispatchWritePackedLarge) {
    {
        DeviceCommandCalculator calculator(ctx_);
        calculator.add_dispatch_write_packed_large(1);

        HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
        std::vector<CQDispatchWritePackedLargeSubCmd> sub_cmds(1);
        command.add_dispatch_write_packed_large(CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_TYPE_UNKNOWN, 0, 1, sub_cmds);
        EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
    }
    {
        DeviceCommandCalculator calculator(ctx_);
        calculator.add_dispatch_write_packed_large(1, 4);

        HostMemDeviceCommand command(ctx_, calculator.write_offset_bytes());
        std::vector<CQDispatchWritePackedLargeSubCmd> sub_cmds(1);

        uint8_t data[4] = {};
        std::vector<ttsl::Span<const uint8_t>> data_collection{{data, 4}};
        command.add_dispatch_write_packed_large(
            CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_TYPE_UNKNOWN, 0, 1, sub_cmds, data_collection, nullptr);
        EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
    }
}

TYPED_TEST(WritePackedCommandTest, CPU_RandomAddDispatchWritePacked) {
    srand(0);
    for (size_t i = 0; i < 100; i++) {
        DeviceCommandCalculator calculator(this->ctx_);
        uint32_t random_start = (rand() % 4) % 32;
        calculator.add_data(random_start);
        uint32_t num_sub_cmds = (rand() % 100) + 1;
        uint32_t sub_cmd_sizeB = (rand() % 2000) + 1;
        uint32_t max_prefetch_command_size = 16384;
        uint32_t packed_write_max_unicast_sub_cmds = 64;

        std::vector<std::pair<uint32_t, uint32_t>> packed_cmd_payloads;
        calculator.insert_write_packed_payloads<TypeParam>(
            num_sub_cmds,
            sub_cmd_sizeB,
            max_prefetch_command_size,
            packed_write_max_unicast_sub_cmds,
            packed_cmd_payloads);

        uint32_t data[2001] = {};
        std::vector<std::pair<const void*, uint32_t>> data_collection;
        data_collection.reserve(num_sub_cmds);
        for (size_t j = 0; j < num_sub_cmds; j++) {
            data_collection.push_back({data, sub_cmd_sizeB});
        }

        HostMemDeviceCommand command(this->ctx_, calculator.write_offset_bytes());
        command.add_data(data, 0, random_start);
        uint32_t curr_sub_cmd_idx = 0;
        for (const auto& [sub_cmd_ct, payload_size] : packed_cmd_payloads) {
            std::vector<TypeParam> sub_cmds(sub_cmd_ct);
            command.add_dispatch_write_packed<TypeParam>(
                0,
                sub_cmd_ct,
                0,
                sub_cmd_sizeB,
                payload_size,
                sub_cmds,
                data_collection,
                packed_write_max_unicast_sub_cmds,
                0,
                false,
                curr_sub_cmd_idx);
            curr_sub_cmd_idx += sub_cmd_ct;
        }
        EXPECT_EQ(command.size_bytes(), command.write_offset_bytes());
    }
}

}  // namespace tt::tt_metal
