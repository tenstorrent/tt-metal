// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/base.h>
#include <gtest/gtest.h>
#include <cstddef>
#include <cstdint>
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include "impl/dispatch/command_queue_common.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include "device_fixture.hpp"
#include "multi_device_fixture.hpp"
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include "impl/context/metal_context.hpp"
#include "tt_cluster.hpp"
#include "tt_metal/test_utils/stimulus.hpp"
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/experimental/pinned_memory.hpp>
#include <tt-metalium/memory/buffer/host_buffer.hpp>
#include "tt_metal/impl/dispatch/vector_aligned.hpp"
#include "tt-metalium/utils/math.hpp"
#include <impl/dispatch/dispatch_mem_map.hpp>
#include <distributed/mesh_device_impl.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

namespace tt::tt_metal {

using namespace tt;
using namespace tt::test_utils;

namespace unit_tests::basic::device {

/// @brief Ping number of bytes for specified grid_size
/// @param device
/// @param byte_size - size in bytes
/// @param l1_byte_address - l1 address to target for all cores
/// @param grid_size - grid size. will ping all cores from {0,0} to grid_size (non-inclusive)
/// @return
bool l1_ping(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const size_t& byte_size,
    const size_t& l1_byte_address,
    const CoreCoord& grid_size) {
    bool pass = true;
    auto inputs = generate_uniform_random_vector<uint32_t>(0, UINT32_MAX, byte_size / sizeof(uint32_t));
    for (int y = 0; y < grid_size.y; y++) {
        for (int x = 0; x < grid_size.x; x++) {
            CoreCoord dest_core(static_cast<size_t>(x), static_cast<size_t>(y));
            slow_dispatch::WriteToL1(*mesh_device, dest_core, l1_byte_address, inputs);
        }
    }

    for (int y = 0; y < grid_size.y; y++) {
        for (int x = 0; x < grid_size.x; x++) {
            CoreCoord dest_core(static_cast<size_t>(x), static_cast<size_t>(y));
            std::vector<uint32_t> dest_core_data;
            slow_dispatch::ReadFromL1(*mesh_device, dest_core, l1_byte_address, byte_size, dest_core_data);
            pass &= (dest_core_data == inputs);
            if (not pass) {
                log_error(tt::LogTest, "Mismatch at Core: ={}", dest_core.str());
            }
        }
    }
    return pass;
}

/// @brief Ping number of bytes for specified channels
/// @param device
/// @param byte_size - size in bytes
/// @param l1_byte_address - l1 address to target for all cores
/// @param num_channels - num_channels. will ping all channels from {0} to num_channels (non-inclusive)
/// @return
bool dram_ping(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const size_t& byte_size,
    const size_t& dram_byte_address,
    const unsigned int& num_channels) {
    bool pass = true;
    auto inputs = generate_uniform_random_vector<uint32_t>(0, UINT32_MAX, byte_size / sizeof(uint32_t));
    for (unsigned int channel = 0; channel < num_channels; channel++) {
        slow_dispatch::WriteToDRAMChannel(*mesh_device, channel, dram_byte_address, inputs);
    }

    for (unsigned int channel = 0; channel < num_channels; channel++) {
        std::vector<uint32_t> dest_channel_data;
        slow_dispatch::ReadFromDRAMChannel(*mesh_device, channel, dram_byte_address, byte_size, dest_channel_data);
        pass &= (dest_channel_data == inputs);
        if (not pass) {
            std::cout << "Mismatch at Channel: " << channel << std::endl;
        }
    }
    return pass;
}

// Checks the mesh-wide properties that MeshDevice establishes once its devices are open against
// what the devices themselves report. Every device has to agree, so comparing each one also covers
// the reference the mesh established from.
void expect_properties_match_devices(const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    const auto devices = mesh_device->impl().get_devices();
    ASSERT_FALSE(devices.empty());
    for (auto* device : devices) {
        EXPECT_EQ(mesh_device->num_hw_cqs(), device->num_hw_cqs());
        EXPECT_EQ(mesh_device->compute_with_storage_grid_size(), device->compute_with_storage_grid_size());
        EXPECT_EQ(mesh_device->grid_size(), device->grid_size());
        EXPECT_EQ(mesh_device->logical_grid_size(), device->logical_grid_size());
        EXPECT_EQ(mesh_device->dram_grid_size(), device->dram_grid_size());
        EXPECT_EQ(mesh_device->l1_size_per_core(), device->l1_size_per_core());
        EXPECT_EQ(mesh_device->dram_size_per_channel(), device->dram_size_per_channel());
        EXPECT_EQ(mesh_device->impl().ethernet_cores(), device->ethernet_cores());
    }
}
}  // namespace unit_tests::basic::device

TEST_F(MeshDeviceFixture, PingAllLegalDramChannels) {
    for (auto& device : this->devices_) {
        {
            size_t start_byte_address = device->allocator()->get_base_allocator_addr(HalMemType::DRAM);
            ASSERT_TRUE(
                unit_tests::basic::device::dram_ping(device, 4, start_byte_address, device->num_dram_channels()));
            ASSERT_TRUE(
                unit_tests::basic::device::dram_ping(device, 12, start_byte_address, device->num_dram_channels()));
            ASSERT_TRUE(
                unit_tests::basic::device::dram_ping(device, 16, start_byte_address, device->num_dram_channels()));
            ASSERT_TRUE(
                unit_tests::basic::device::dram_ping(device, 1024, start_byte_address, device->num_dram_channels()));
            ASSERT_TRUE(unit_tests::basic::device::dram_ping(
                device, 2 * 1024, start_byte_address, device->num_dram_channels()));
            ASSERT_TRUE(unit_tests::basic::device::dram_ping(
                device, 32 * 1024, start_byte_address, device->num_dram_channels()));
        }
        {
            size_t start_byte_address = device->dram_size_per_channel() - (32 * 1024);
            ASSERT_TRUE(
                unit_tests::basic::device::dram_ping(device, 4, start_byte_address, device->num_dram_channels()));
            ASSERT_TRUE(
                unit_tests::basic::device::dram_ping(device, 12, start_byte_address, device->num_dram_channels()));
            ASSERT_TRUE(
                unit_tests::basic::device::dram_ping(device, 16, start_byte_address, device->num_dram_channels()));
            ASSERT_TRUE(
                unit_tests::basic::device::dram_ping(device, 1024, start_byte_address, device->num_dram_channels()));
            ASSERT_TRUE(unit_tests::basic::device::dram_ping(
                device, 2 * 1024, start_byte_address, device->num_dram_channels()));
            ASSERT_TRUE(unit_tests::basic::device::dram_ping(
                device, 32 * 1024, start_byte_address, device->num_dram_channels()));
        }
    }
}
TEST_F(MeshDeviceFixture, PingIllegalDramChannels) {
    for (auto& device : this->devices_) {
        auto num_channels = device->num_dram_channels() + 1;
        size_t start_byte_address = device->allocator()->get_base_allocator_addr(HalMemType::DRAM);
        ;
        ASSERT_ANY_THROW(unit_tests::basic::device::dram_ping(device, 4, start_byte_address, num_channels));
    }
}

TEST_F(MeshDeviceFixture, TensixPingAllLegalL1Cores) {
    for (auto& device : this->devices_) {
        {
            size_t start_byte_address = device->allocator()->get_base_allocator_addr(HalMemType::L1);
            ASSERT_TRUE(unit_tests::basic::device::l1_ping(device, 4, start_byte_address, device->logical_grid_size()));
            ASSERT_TRUE(
                unit_tests::basic::device::l1_ping(device, 12, start_byte_address, device->logical_grid_size()));
            ASSERT_TRUE(
                unit_tests::basic::device::l1_ping(device, 16, start_byte_address, device->logical_grid_size()));
            ASSERT_TRUE(
                unit_tests::basic::device::l1_ping(device, 1024, start_byte_address, device->logical_grid_size()));
            ASSERT_TRUE(
                unit_tests::basic::device::l1_ping(device, 2 * 1024, start_byte_address, device->logical_grid_size()));
            ASSERT_TRUE(
                unit_tests::basic::device::l1_ping(device, 32 * 1024, start_byte_address, device->logical_grid_size()));
        }
        {
            size_t start_byte_address = device->l1_size_per_core() - (32 * 1024);
            ASSERT_TRUE(unit_tests::basic::device::l1_ping(device, 4, start_byte_address, device->logical_grid_size()));
            ASSERT_TRUE(
                unit_tests::basic::device::l1_ping(device, 12, start_byte_address, device->logical_grid_size()));
            ASSERT_TRUE(
                unit_tests::basic::device::l1_ping(device, 16, start_byte_address, device->logical_grid_size()));
            ASSERT_TRUE(
                unit_tests::basic::device::l1_ping(device, 1024, start_byte_address, device->logical_grid_size()));
            ASSERT_TRUE(
                unit_tests::basic::device::l1_ping(device, 2 * 1024, start_byte_address, device->logical_grid_size()));
            ASSERT_TRUE(
                unit_tests::basic::device::l1_ping(device, 32 * 1024, start_byte_address, device->logical_grid_size()));
        }
    }
}

TEST_F(MeshDeviceFixture, TensixPingIllegalL1Cores) {
    for (auto& device : this->devices_) {
        auto grid_size = device->logical_grid_size();
        grid_size.x++;
        grid_size.y++;
        size_t start_byte_address = device->allocator()->get_base_allocator_addr(HalMemType::L1);
        ASSERT_ANY_THROW(unit_tests::basic::device::l1_ping(device, 4, start_byte_address, grid_size));
    }
}

// Harvesting tests

// Test methodology:
// 1. Host write single uint32_t value to each L1 bank
// 2. Launch a kernel to read and increment the value in each bank
// 3. Host validates that the value from step 1 has been incremented
// Purpose of this test is to ensure that L1 reader/writer APIs do not target harvested cores
TEST_F(MeshDeviceFixture, TensixValidateKernelDoesNotTargetHarvestedCores) {
    for (auto& mesh_device : this->devices_) {
        uint32_t num_l1_banks = mesh_device->allocator()->get_num_banks(BufferType::L1);
        std::vector<uint32_t> host_input(1);
        std::map<uint32_t, uint32_t> bank_id_to_value;
        uint32_t l1_address = mesh_device->l1_size_per_core() - 2048;
        for (uint32_t bank_id = 0; bank_id < num_l1_banks; bank_id++) {
            host_input[0] = bank_id + 1;
            bank_id_to_value[bank_id] = host_input.at(0);
            CoreCoord logical_core = mesh_device->allocator()->get_logical_core_from_bank_id(bank_id);
            uint32_t write_address = l1_address + mesh_device->allocator()->get_bank_offset(BufferType::L1, bank_id);
            slow_dispatch::WriteToL1(*mesh_device, logical_core, write_address, host_input);
        }

        auto& cq = mesh_device->mesh_command_queue(0);
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        std::string kernel_name = "tests/tt_metal/tt_metal/test_kernels/misc/ping_legal_l1s.cpp";
        CoreCoord logical_target_core(0, 0);
        uint32_t intermediate_l1_addr = mesh_device->allocator()->get_base_allocator_addr(HalMemType::L1);
        uint32_t size_bytes = host_input.size() * sizeof(uint32_t);

        // Metal 2.0 program. config_1xx applies only on Wormhole/Blackhole and is ignored on Quasar.
        const KernelSpecName PING_KERNEL{"ping_legal_l1s"};
        KernelSpec ping_spec{
            .unique_id = PING_KERNEL,
            .source = kernel_name,
            .compile_time_args =
                {{"base_l1_address", l1_address},
                 {"intermediate_l1_addr", intermediate_l1_addr},
                 {"size_bytes", size_bytes}},
            .hw_config = DataMovementHardwareConfig{
                .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = tt_metal::NOC::NOC_0}}};
        ProgramSpec spec{
            .name = "ping_legal_l1s",
            .kernels = {ping_spec},
            .work_units = {{.name = "main", .kernels = {PING_KERNEL}, .target_nodes = logical_target_core}},
        };
        tt_metal::Program program(*mesh_device, spec);
        program.set_program_run_args(ProgramRunArgs{});

        workload.add_program(device_range, std::move(program));
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);

        std::vector<uint32_t> output;
        for (uint32_t bank_id = 0; bank_id < num_l1_banks; bank_id++) {
            CoreCoord logical_core = mesh_device->allocator()->get_logical_core_from_bank_id(bank_id);
            uint32_t read_address = l1_address + mesh_device->allocator()->get_bank_offset(BufferType::L1, bank_id);
            slow_dispatch::ReadFromL1(*mesh_device, logical_core, read_address, size_bytes, output);
            ASSERT_EQ(output.size(), host_input.size());
            uint32_t expected_value =
                bank_id_to_value.at(bank_id) + 1;  // ping_legal_l1s kernel increments each value it reads
            ASSERT_TRUE(output.at(0) == expected_value) << "Logical core " + logical_core.str() + " should have " +
                                                               std::to_string(expected_value) + " but got " +
                                                               std::to_string(output.at(0));
        }
    }
}

// For a given collection of MMIO device and remote devices, ensure that channels are unique
TEST_F(MeshDeviceFixture, TestDeviceToHostMemChannelAssignment) {
    std::unordered_map<ChipId, std::set<ChipId>> mmio_device_to_device_group;
    for (unsigned int dev_id = 0; dev_id < this->devices_.size(); dev_id++) {
        ChipId assoc_mmio_dev_id =
            tt::tt_metal::MetalContext::instance().get_cluster().get_associated_mmio_device(dev_id);
        std::set<ChipId>& device_ids = mmio_device_to_device_group[assoc_mmio_dev_id];
        device_ids.insert(dev_id);
    }

    for (const auto& [mmio_dev_id, device_group] : mmio_device_to_device_group) {
        EXPECT_EQ(
            tt::tt_metal::MetalContext::instance().get_cluster().get_num_host_channels(mmio_dev_id),
            device_group.size());
        std::unordered_set<uint16_t> channels;
        for (const ChipId& device_id : device_group) {
            channels.insert(
                tt::tt_metal::MetalContext::instance().get_cluster().get_assigned_channel_for_device(device_id));
        }
        EXPECT_EQ(channels.size(), device_group.size());
    }
}

// Test to ensure writing from 16B aligned L1 address to 16B aligned PCIe address works
TEST_F(MeshDeviceFixture, TensixTestL1ToPCIeAt16BAlignedAddress) {
    auto mesh_device = this->devices_.at(0);
    auto* device = mesh_device->impl().get_devices()[0];
    auto& cq = mesh_device->mesh_command_queue(0);
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    EXPECT_TRUE(device->is_mmio_capable());
    CoreCoord logical_core(0, 0);

    uint32_t base_l1_src_address = mesh_device->allocator()->get_base_allocator_addr(HalMemType::L1) +
                                   MetalContext::instance().hal().get_alignment(HalMemType::L1);
    // This is a slow dispatch test dispatch core type is needed to query DispatchMemMap
    uint32_t base_pcie_dst_address =
        MetalContext::instance().dispatch_mem_map().get_host_command_queue_addr(CommandQueueHostAddrType::UNRESERVED) +
        MetalContext::instance().hal().get_alignment(HalMemType::L1);

    uint32_t size_bytes = 2048 * 128;
    std::vector<uint32_t> src = generate_uniform_random_vector<uint32_t>(0, UINT32_MAX, size_bytes / sizeof(uint32_t));
    EXPECT_EQ(MetalContext::instance().hal().get_alignment(HalMemType::L1), 16);
    uint32_t num_16b_writes = size_bytes / MetalContext::instance().hal().get_alignment(HalMemType::L1);

    tt_metal::detail::WriteToDeviceL1(device, logical_core, base_l1_src_address, src);

    // Metal 2.0 program. config_1xx applies only on Wormhole/Blackhole and is ignored on Quasar.
    const KernelSpecName PCIE_WRITE_KERNEL{"pcie_write_16b"};
    KernelSpec pcie_write_spec{
        .unique_id = PCIE_WRITE_KERNEL,
        .source =
            "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/command_queue/pcie_write_16b_named_args.cpp",
        .compile_time_args =
            {{"base_l1_src_address", base_l1_src_address},
             {"base_pcie_dst_address", base_pcie_dst_address},
             {"num_16b_writes", num_16b_writes}},
        .hw_config = DataMovementHardwareConfig{
            .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_0_default}}};
    ProgramSpec spec{
        .name = "pcie_write_16b",
        .kernels = {pcie_write_spec},
        .work_units = {{.name = "main", .kernels = {PCIE_WRITE_KERNEL}, .target_nodes = logical_core}},
    };
    tt_metal::Program program(*mesh_device, spec);
    program.set_program_run_args(ProgramRunArgs{});
    workload.add_program(device_range, std::move(program));

    distributed::EnqueueMeshWorkload(cq, workload, true);

    std::vector<uint32_t> result(size_bytes / sizeof(uint32_t));
    ChipId mmio_device_id =
        tt::tt_metal::MetalContext::instance().get_cluster().get_associated_mmio_device(device->id());
    uint16_t channel =
        tt::tt_metal::MetalContext::instance().get_cluster().get_assigned_channel_for_device(device->id());
    tt::tt_metal::MetalContext::instance().get_cluster().read_sysmem(
        result.data(), size_bytes, base_pcie_dst_address, mmio_device_id, channel);

    EXPECT_EQ(src, result);
}

// One risc caches L1 address then polls for expected value that other risc on same core writes after some delay
// Expected test scenarios:
// 1. `invalidate_cache` is true: pass
// 2. `invalidate_cache` is false: hang because periodic HW cache flush is default disabled
// 3. `invalidate_cache` is false and env var `TT_METAL_ENABLE_HW_CACHE_INVALIDATION` is set: pass
TEST_F(BlackholeSingleCardFixture, TensixL1DataCache) {
    CoreCoord core{0, 0};

    uint32_t l1_unreserved_base = this->device().allocator()->get_base_allocator_addr(HalMemType::L1);
    std::vector<uint32_t> random_vec(1, 0xDEADBEEF);
    slow_dispatch::WriteToL1(this->device(), core, l1_unreserved_base, random_vec);

    uint32_t value_to_write = 39;
    bool invalidate_cache =
        true;  // To make sure this test passes on CI set this to true but can be modified for local debug
    // A plain L1 word (cleared below) is the handshake flag between the two kernels.
    uint32_t flag_addr = l1_unreserved_base + 64;
    std::vector<uint32_t> zero(1, 0);
    slow_dispatch::WriteToL1(this->device(), core, flag_addr, zero);

    const KernelSpecName POLL_KERNEL{"poll_l1"};
    const KernelSpecName WRITE_KERNEL{"write_to_break_poll"};
    KernelSpec poll_spec{
        .unique_id = POLL_KERNEL,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/poll_l1.cpp",
        .runtime_arg_schema = {.runtime_arg_names = {"poll_addr", "value", "flag_addr", "invalidate_cache"}},
        .hw_config = DataMovementHardwareConfig{
            .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = tt_metal::NOC::NOC_0}}};
    KernelSpec write_spec{
        .unique_id = WRITE_KERNEL,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/write_to_break_poll.cpp",
        .runtime_arg_schema = {.runtime_arg_names = {"poll_addr", "value", "flag_addr"}},
        .hw_config = DataMovementHardwareConfig{
            .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = tt_metal::DataMovementProcessor::RISCV_1, .noc = tt_metal::NOC::NOC_1}}};
    ProgramSpec spec{
        .name = "l1_data_cache",
        .kernels = {poll_spec, write_spec},
        .work_units = {{.name = "main", .kernels = {POLL_KERNEL, WRITE_KERNEL}, .target_nodes = core}},
    };
    tt_metal::Program program(this->device(), spec);
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = POLL_KERNEL,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                core,
                {{"poll_addr", l1_unreserved_base},
                 {"value", value_to_write},
                 {"flag_addr", flag_addr},
                 {"invalidate_cache", static_cast<uint32_t>(invalidate_cache)}})},
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITE_KERNEL,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                core, {{"poll_addr", l1_unreserved_base}, {"value", value_to_write}, {"flag_addr", flag_addr}})}};
    program.set_program_run_args(run_args);
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    workload.add_program(distributed::MeshCoordinateRange(zero_coord, zero_coord), std::move(program));

    auto& cq = this->device().mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    slow_dispatch::ReadFromL1(this->device(), core, l1_unreserved_base, sizeof(uint32_t), random_vec);
    EXPECT_EQ(random_vec[0], value_to_write);
}

// Test to verify that logical to virtual coordinate mapping is correct.
// Reads mapping from L1 memory and compares it to the host mapping.
TEST_F(MeshDeviceFixture, VerifyLogicalToVirtualMap) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar firmware does not define or populate the worker logical-to-virtual coordinate tables "
                        "(worker_logical_{col,row}_to_virtual_{col,row}), so the kernel cannot link.";
    }
    std::map<CoreCoord, CoreCoord> logical_to_virtual_map;

    auto mesh_device = this->devices_.at(0);
    auto& cq = mesh_device->mesh_command_queue(0);
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    auto logical_grid_size = mesh_device->logical_grid_size();
    for (int r = 0; r < logical_grid_size.y; r++) {
        for (int c = 0; c < logical_grid_size.x; c++) {
            CoreCoord logical_coord(c, r);
            auto virtual_coord = mesh_device->virtual_core_from_logical_core(logical_coord, CoreType::WORKER);
            logical_to_virtual_map[logical_coord] = virtual_coord;
        }
    }

    CoreRange logical_core_range(CoreCoord(0, 0), CoreCoord(logical_grid_size.x - 1, logical_grid_size.y - 1));
    uint32_t l1_unreserved_base = mesh_device->allocator()->get_base_allocator_addr(HalMemType::L1);
    std::array<std::vector<uint32_t>, 2> host_buffers;
    uint32_t read_size = sizeof(uint32_t) * (logical_grid_size.x + logical_grid_size.y);

    auto kernel0_l1_address = l1_unreserved_base;
    auto kernel1_l1_address = l1_unreserved_base + (tt::round_up(logical_grid_size.x, 4) * sizeof(uint32_t)) +
                              (tt::round_up(logical_grid_size.y, 4) * sizeof(uint32_t));

    // Metal 2.0 program: the same kernel source on both data movement RISCs, each writing its table to its own L1
    // address. config_1xx applies only on Wormhole/Blackhole and is ignored on Quasar.
    const std::string table_kernel = "tests/tt_metal/tt_metal/test_kernels/dataflow/read_logical_to_virtual_table.cpp";
    const KernelSpecName TABLE_KERNEL_0{"read_table_riscv_0"};
    const KernelSpecName TABLE_KERNEL_1{"read_table_riscv_1"};
    KernelSpec table_spec_0{
        .unique_id = TABLE_KERNEL_0,
        .source = table_kernel,
        .compile_time_args =
            {{"table_address", kernel0_l1_address},
             {"num_logical_cols", logical_grid_size.x},
             {"num_logical_rows", logical_grid_size.y}},
        .hw_config = DataMovementHardwareConfig{
            .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = tt_metal::NOC::NOC_0}}};
    KernelSpec table_spec_1{
        .unique_id = TABLE_KERNEL_1,
        .source = table_kernel,
        .compile_time_args =
            {{"table_address", kernel1_l1_address},
             {"num_logical_cols", logical_grid_size.x},
             {"num_logical_rows", logical_grid_size.y}},
        .hw_config = DataMovementHardwareConfig{
            .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = tt_metal::DataMovementProcessor::RISCV_1, .noc = tt_metal::NOC::NOC_1}}};
    ProgramSpec spec{
        .name = "read_logical_to_virtual_table",
        .kernels = {table_spec_0, table_spec_1},
        .work_units =
            {{.name = "main", .kernels = {TABLE_KERNEL_0, TABLE_KERNEL_1}, .target_nodes = logical_core_range}},
    };
    tt_metal::Program program(*mesh_device, spec);
    program.set_program_run_args(ProgramRunArgs{});
    workload.add_program(device_range, std::move(program));

    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    for (size_t x = 0; x < logical_grid_size.x; x++) {
        for (size_t y = 0; y < logical_grid_size.y; y++) {
            CoreCoord logical_core(x, y);
            slow_dispatch::ReadFromL1(*mesh_device, logical_core, kernel0_l1_address, read_size, host_buffers[0]);
            slow_dispatch::ReadFromL1(*mesh_device, logical_core, kernel1_l1_address, read_size, host_buffers[1]);

            for (size_t index = 0; index < host_buffers.size(); index++) {
                std::vector<uint32_t> logical_col_to_virtual_col(logical_grid_size.x);
                std::vector<uint32_t> logical_row_to_virtual_row(logical_grid_size.y);
                size_t host_buffer_offset = 0;

                for (size_t i = 0; i < logical_grid_size.x; i++) {
                    logical_col_to_virtual_col[i] = host_buffers[index][host_buffer_offset++];
                }
                for (size_t i = 0; i < logical_grid_size.y; i++) {
                    logical_row_to_virtual_row[i] = host_buffers[index][host_buffer_offset++];
                }

                for (auto test_coords : logical_to_virtual_map) {
                    auto virtual_coord = tt_xy_pair{
                        logical_col_to_virtual_col[test_coords.first.x],
                        logical_row_to_virtual_row[test_coords.first.y]};
                    EXPECT_EQ(test_coords.second, virtual_coord)
                        << "At logical core X,Y " << x << "," << y << " on RISCV_" << index
                        << " logical coord: " << test_coords.first.str()
                        << " does not match expected virtual coord: " << test_coords.second.str()
                        << " instead found virtual coord: " << virtual_coord.str();
                }
            }
        }
    }
}

// Test to ensure writing from 16B aligned L1 address to 16B aligned pinned memory works using MeshDevice
TEST_F(MeshDeviceFixture, MeshL1ToPinnedMemoryAt16BAlignedAddress) {
    using tt::tt_metal::distributed::EnqueueMeshWorkload;
    using tt::tt_metal::distributed::MeshCoordinate;
    using tt::tt_metal::distributed::MeshCoordinateRange;
    using tt::tt_metal::distributed::MeshCoordinateRangeSet;
    using tt::tt_metal::distributed::MeshWorkload;
    using tt::tt_metal::experimental::PinnedMemory;

    auto mesh_device = devices_.at(0);

    // Skip if mapping to NOC isn't supported on this system
    if (!experimental::GetMemoryPinningParameters(*mesh_device).can_map_to_noc) {
        GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
    }

    // Use first device from the mesh for this test
    MeshCoordinate target_coord(0, 0);
    Device* device = mesh_device->impl().get_device(target_coord);
    EXPECT_TRUE(device->is_mmio_capable());

    CoreCoord logical_core(0, 0);

    uint32_t base_l1_src_address = device->allocator()->get_base_allocator_addr(HalMemType::L1) +
                                   MetalContext::instance().hal().get_alignment(HalMemType::L1);

    uint32_t size_bytes = 2048 * 128;
    std::vector<uint32_t> src =
        tt::test_utils::generate_uniform_random_vector<uint32_t>(0, UINT32_MAX, size_bytes / sizeof(uint32_t));
    EXPECT_EQ(MetalContext::instance().hal().get_alignment(HalMemType::L1), 16);
    uint32_t num_16b_writes = size_bytes / MetalContext::instance().hal().get_write_alignment(HalMemType::HOST);

    // Allocate and pin host memory
    auto aligned_buf = std::make_shared<tt::tt_metal::vector_aligned<uint32_t>>(size_bytes / sizeof(uint32_t), 0);
    tt::tt_metal::HostBuffer host_buffer_view(
        ttsl::Span<uint32_t>(aligned_buf->data(), aligned_buf->size()), tt::tt_metal::MemoryPin(aligned_buf));
    auto coordinate_range_set = MeshCoordinateRangeSet(MeshCoordinateRange(target_coord, target_coord));
    auto pinned_memory = experimental::PinnedMemory::Create(
        *mesh_device,
        coordinate_range_set,
        host_buffer_view,
        true  // map_to_noc
    );
    ASSERT_EQ(
        reinterpret_cast<uintptr_t>(aligned_buf->data()) %
            MetalContext::instance().hal().get_write_alignment(HalMemType::HOST),
        0);

    // Write source data to L1
    tt_metal::detail::WriteToDeviceL1(device, logical_core, base_l1_src_address, src);

    auto noc_addr = pinned_memory->get_noc_addr(device->id());
    ASSERT_TRUE(noc_addr.has_value());
    ASSERT_EQ(noc_addr.value().device_id, device->id());

    uint32_t dst_lo = static_cast<uint32_t>(noc_addr.value().addr & 0xFFFFFFFFull);
    uint32_t dst_hi = static_cast<uint32_t>(noc_addr.value().addr >> 32);
    uint32_t pcie_xy_enc = noc_addr.value().pcie_xy_enc;

    const KernelSpecName PCIE_WRITE_KERNEL{"pcie_write_16b_wwrite"};
    KernelSpec pcie_write_spec{
        .unique_id = PCIE_WRITE_KERNEL,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/command_queue/pcie_write_16b_wwrite.cpp",
        .compile_time_args =
            {{"base_l1_src_address", base_l1_src_address},
             {"dst_pcie_lo", dst_lo},
             {"dst_pcie_hi", dst_hi},
             {"num_16b_writes", num_16b_writes},
             {"pcie_xy_enc", pcie_xy_enc}},
        .hw_config = DataMovementHardwareConfig{
            .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_0_default}}};
    ProgramSpec spec{
        .name = "pcie_write_16b_wwrite",
        .kernels = {pcie_write_spec},
        .work_units = {{.name = "main", .kernels = {PCIE_WRITE_KERNEL}, .target_nodes = logical_core}},
    };
    tt_metal::Program program(*mesh_device, spec);
    program.set_program_run_args(ProgramRunArgs{});

    // Create mesh workload and add program
    MeshWorkload mesh_workload;
    MeshCoordinateRange device_range(target_coord, target_coord);
    mesh_workload.add_program(device_range, std::move(program));

    // Launch workload using mesh command queue
    auto& mesh_cq = mesh_device->mesh_command_queue(0);
    EnqueueMeshWorkload(mesh_cq, mesh_workload, true);  // blocking = true

    // Verify the data was written correctly to pinned memory
    // Compare with a std::vector copy to avoid allocator type mismatch in EXPECT_EQ
    std::vector<uint32_t> aligned_copy(aligned_buf->begin(), aligned_buf->end());
    EXPECT_EQ(src, aligned_copy);
}

// Blackhole splits a 64-bit destination across NOC_RET_ADDR_LO and NOC_RET_ADDR_MID. Guards against the burst loop
// in cq_noc_async_write_with_state_any_len reprogramming only LO, which would leave MID on the previous 4GB window
// once the destination carries past 2^32 and send the rest of the transfer there. The kernel disables sending, so
// the synthetic destination below needs no mapping behind it.
TEST_F(MeshDeviceFixture, WriteWithStateAnyLenUpdatesRetAddrMidOnCarry) {
    using tt::tt_metal::distributed::EnqueueMeshWorkload;
    using tt::tt_metal::distributed::MeshCoordinate;
    using tt::tt_metal::distributed::MeshCoordinateRange;
    using tt::tt_metal::distributed::MeshWorkload;

    if (MetalContext::instance().get_cluster().arch() != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "NOC_RET_ADDR_MID only carries address bits on Blackhole";
    }

    auto mesh_device = devices_.at(0);
    MeshCoordinate target_coord(0, 0);
    Device* device = mesh_device->impl().get_device(target_coord);
    CoreCoord logical_core(0, 0);

    uint32_t l1_base = device->allocator()->get_base_allocator_addr(HalMemType::L1) +
                       MetalContext::instance().hal().get_alignment(HalMemType::L1);
    uint32_t result_addr = l1_base;
    uint32_t src_addr = l1_base + 64;

    // Start one burst below a 4GB boundary so the second burst is the first one on the far side of it.
    constexpr uint64_t dst_base = 0x1FFFFC000ull;
    constexpr uint32_t total_bytes = 64 * 1024;

    const KernelSpecName MID_CARRY_KERNEL{"pcie_write_mid_carry"};
    KernelSpec mid_carry_spec{
        .unique_id = MID_CARRY_KERNEL,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/command_queue/pcie_write_mid_carry.cpp",
        .compile_time_args =
            {{"dst_lo", static_cast<uint32_t>(dst_base & 0xFFFFFFFFull)},
             {"dst_hi", static_cast<uint32_t>(dst_base >> 32)},
             {"pcie_xy_enc", 0u},  // unused because nothing is sent
             {"total_bytes", total_bytes},
             {"result_l1_addr", result_addr},
             {"src_l1_addr", src_addr}},
        .hw_config = DataMovementHardwareConfig{
            .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_0_default}}};
    ProgramSpec spec{
        .name = "pcie_write_mid_carry",
        .kernels = {mid_carry_spec},
        .work_units = {{.name = "main", .kernels = {MID_CARRY_KERNEL}, .target_nodes = logical_core}},
    };
    tt_metal::Program program(*mesh_device, spec);
    program.set_program_run_args(ProgramRunArgs{});

    MeshWorkload workload;
    MeshCoordinateRange device_range(target_coord, target_coord);
    workload.add_program(device_range, std::move(program));
    EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload, true);

    std::vector<uint32_t> result;
    tt_metal::detail::ReadFromDeviceL1(device, logical_core, result_addr, 4 * sizeof(uint32_t), result);
    ASSERT_EQ(result.size(), 4u);

    EXPECT_EQ(result[0], result[2]) << "NOC_RET_ADDR_MID did not follow the destination across a 4GB boundary";
    EXPECT_EQ(result[1], result[3]) << "NOC_RET_ADDR_LO does not match the final burst";
}

// Test that slow dispatch users get full grid access (no reserved dispatch cores)
TEST_F(MeshDeviceFixture, SlowDispatchFullGridAccess) {
    const auto& rt_options = MetalContext::instance().rtoptions();
    if (rt_options.get_fast_dispatch()) {
        GTEST_SKIP() << "This test can only be run with Slow Dispatch mode.";
    }

    const auto& cluster = MetalContext::instance().get_cluster();
    if (cluster.arch() != tt::ARCH::BLACKHOLE || rt_options.get_target_device() == tt::TargetDevice::Emule) {
        GTEST_SKIP() << "Grid expansion is only enabled on Blackhole real hardware and the simulator.";
    }

    for (const auto& mesh_device : devices_) {
        for (const auto& coord : distributed::MeshCoordinateRange(mesh_device->shape())) {
            auto* device = mesh_device->impl().get_device(coord);
            auto compute_grid = device->compute_with_storage_grid_size();
            auto logical_grid = device->logical_grid_size();

            EXPECT_EQ(compute_grid.x, logical_grid.x)
                << "Device " << device->id() << ": compute grid X (" << compute_grid.x
                << ") != logical grid X (" << logical_grid.x << ")";
            EXPECT_EQ(compute_grid.y, logical_grid.y)
                << "Device " << device->id() << ": compute grid Y (" << compute_grid.y
                << ") != logical grid Y (" << logical_grid.y << ")";

            log_info(
                tt::LogTest,
                "Device {}: compute_grid={}x{}, logical_grid={}x{} - FULL GRID ACCESS ✓",
                device->id(),
                compute_grid.x,
                compute_grid.y,
                logical_grid.x,
                logical_grid.y);
        }

        // Validate that buffers can be created and used with the full grid
        uint32_t single_tile_size = ::tt::tile_size(DataFormat::UInt32);
        const uint32_t num_tiles = 128;

        distributed::DeviceLocalBufferConfig buffer_config{
            .page_size = single_tile_size, .buffer_type = BufferType::L1, .bottom_up = false};
        distributed::ReplicatedBufferConfig global_config{.size = num_tiles * single_tile_size};
        auto mesh_buffer = distributed::MeshBuffer::create(global_config, buffer_config, mesh_device.get());

        std::vector<uint32_t> src_vec(num_tiles * single_tile_size / sizeof(uint32_t), 0);
        std::iota(src_vec.begin(), src_vec.end(), 42);
        EnqueueWriteMeshBuffer(mesh_device->mesh_command_queue(0), mesh_buffer, src_vec);
        Finish(mesh_device->mesh_command_queue(0));

        std::vector<uint32_t> dst_vec = {};
        EnqueueReadMeshBuffer(mesh_device->mesh_command_queue(0), dst_vec, mesh_buffer, true);
        EXPECT_EQ(dst_vec, src_vec) << "Buffer operations failed with full grid in slow dispatch mode";
    }
}

TEST_F(GenericMeshDeviceFixture, MeshPropertiesMatchDevices) {
    unit_tests::basic::device::expect_properties_match_devices(mesh_device_);
}

TEST_F(GenericMeshDeviceFixture, MeshPropertiesMatchDevicesAfterReshape) {
    // A reshape swaps the view out from under the established properties, so they have to be
    // re-established against the new one. Any mesh reshapes to a line of the same size.
    const distributed::MeshShape line_shape(1, mesh_device_->num_devices());
    mesh_device_->reshape(line_shape);
    ASSERT_EQ(mesh_device_->shape(), line_shape);
    unit_tests::basic::device::expect_properties_match_devices(mesh_device_);
}

}  // namespace tt::tt_metal
