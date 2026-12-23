// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/base.h>
#include <gtest/gtest.h>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "device_fixture.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include "tt_metal/test_utils/env_vars.hpp"
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-umd/types/arch.hpp>
#include <tt-umd/types/xy_pair.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "llrt/hal.hpp"
#include "distributed/mesh_device_impl.hpp"
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

using namespace tt;
using namespace tt::test_utils;
using namespace tt::tt_metal;

namespace unit_tests::basic::test_noc {

const uint32_t init_value = 0x1234B33F;

uint32_t ReadRegFromDevice(
    const std::shared_ptr<distributed::MeshDevice>& device,
    const CoreCoord& logical_core,
    uint32_t address,
    uint32_t& regval) {
    tt::tt_metal::MetalContext::instance().get_cluster().l1_barrier(device->get_device_ids()[0]);
    auto worker_core = device->worker_core_from_logical_core(logical_core);
    tt::tt_metal::MetalContext::instance().get_cluster().read_reg(
        &regval, tt_cxy_pair(device->get_device_ids()[0], worker_core), address);
    return regval;
}

uint32_t read_reg(const std::shared_ptr<distributed::MeshDevice>& device, CoreCoord logical_node, uint32_t reg_addr) {
    // Read and return reg value form reading
    uint32_t reg_data = unit_tests::basic::test_noc::init_value;
    ReadRegFromDevice(device, logical_node, reg_addr, reg_data);
    return reg_data;
}

void read_translation_table(
    const std::shared_ptr<distributed::MeshDevice>& device,
    CoreCoord logical_node,
    std::vector<unsigned int>& x_remap,
    std::vector<unsigned int>& y_remap) {
    auto x_reg_addrs_full = tt::tt_metal::MetalContext::instance().hal().get_noc_x_id_translate_table();
    auto y_reg_addrs_full = tt::tt_metal::MetalContext::instance().hal().get_noc_y_id_translate_table();
    std::vector<uint32_t> x_reg_addrs = {
        x_reg_addrs_full[0], x_reg_addrs_full[1], x_reg_addrs_full[2], x_reg_addrs_full[3]};
    x_remap.clear();
    std::vector<uint32_t> y_reg_addrs = {
        y_reg_addrs_full[0], y_reg_addrs_full[1], y_reg_addrs_full[2], y_reg_addrs_full[3]};
    y_remap.clear();
    for (const auto& reg_addr : x_reg_addrs) {
        auto regval = read_reg(device, logical_node, reg_addr);
        for (int i = 0; i < 8; i++) {
            x_remap.push_back(regval & 0xF);
            regval = regval >> 4;
        }
    }
    for (const auto& reg_addr : y_reg_addrs) {
        auto regval = read_reg(device, logical_node, reg_addr);
        ASSERT_NE(regval, init_value);  // Need to make sure we read in valid reg
        for (int i = 0; i < 8; i++) {
            y_remap.push_back(regval & 0xF);
            regval = regval >> 4;
        }
    }
}

}  // namespace unit_tests::basic::test_noc

TEST(NOC, TensixSingleDeviceHarvestingPrints) {
    auto arch = tt::get_arch_from_string(get_umd_arch_name());
    std::shared_ptr<distributed::MeshDevice> mesh_device;
    ChipId id = *tt::tt_metal::MetalContext::instance().get_cluster().all_chip_ids().begin();
    const auto& dispatch_core_config = tt::tt_metal::MetalContext::instance().resolve_dispatch_core_config();
    mesh_device = distributed::MeshDevice::create_unit_mesh(
        id, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, dispatch_core_config);

    CoreCoord unharvested_logical_grid_size;
    switch (arch) {
        case tt::ARCH::WORMHOLE_B0: unharvested_logical_grid_size = CoreCoord(8, 10); break;
        case tt::ARCH::BLACKHOLE: unharvested_logical_grid_size = CoreCoord(14, 10); break;
        case tt::ARCH::QUASAR: unharvested_logical_grid_size = CoreCoord(8, 4); break;
        default: TT_THROW("Unsupported arch {}", get_umd_arch_name());
    }
    auto logical_grid_size = mesh_device->logical_grid_size();
    if (logical_grid_size == unharvested_logical_grid_size) {
        log_info(tt::LogTest, "Harvesting Disabled in SW");
    } else {
        log_info(tt::LogTest, "Harvesting Enabled in SW");
        log_info(tt::LogTest, "Number of Harvested Rows={}", unharvested_logical_grid_size.y - logical_grid_size.y);
    }

    log_info(tt::LogTest, "Logical -- Virtual Mapping");
    log_info(tt::LogTest, "[Logical <-> Virtual] Coordinates");
    for (int r = 0; r < logical_grid_size.y; r++) {
        std::string output_row;
        for (int c = 0; c < logical_grid_size.x; c++) {
            const CoreCoord logical_coord(c, r);
            const auto noc_coord = mesh_device->worker_core_from_logical_core(logical_coord);
            output_row += "{L[x" + std::to_string(c);
            output_row += "-y" + std::to_string(r);
            output_row += "]:V[x" + std::to_string(noc_coord.x);
            output_row += "-y" + std::to_string(noc_coord.y);
            output_row += "]}, ";
        }
        log_info(tt::LogTest, "{}", output_row);
    }
    ASSERT_TRUE(mesh_device->close());
}

TEST(NOC, TensixVerifyNocNodeIDs) {
    std::shared_ptr<distributed::MeshDevice> mesh_device;
    const unsigned int device_id = *tt::tt_metal::MetalContext::instance().get_cluster().all_chip_ids().begin();
    const auto& dispatch_core_config = tt::tt_metal::MetalContext::instance().resolve_dispatch_core_config();
    mesh_device = distributed::MeshDevice::create_unit_mesh(
        device_id, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, dispatch_core_config);

    uint32_t MY_NOC_ENCODING_REG = tt::tt_metal::MetalContext::instance().hal().get_noc_encoding_reg();

    // Ping all the Noc Nodes
    auto logical_grid_size = mesh_device->logical_grid_size();
    for (size_t y = 0; y < logical_grid_size.y; y++) {
        for (size_t x = 0; x < logical_grid_size.x; x++) {
            auto worker_core = mesh_device->worker_core_from_logical_core(CoreCoord(x, y));
            // Read register from specific node
            uint32_t node_id_regval;
            node_id_regval = unit_tests::basic::test_noc::read_reg(mesh_device, CoreCoord(x, y), MY_NOC_ENCODING_REG);
            ASSERT_NE(
                node_id_regval, unit_tests::basic::test_noc::init_value);  // Need to make sure we read in valid reg
            // Check it matches software translated xy
            uint32_t node_id_mask = tt::tt_metal::MetalContext::instance().hal().get_noc_node_id_mask();
            uint32_t node_id_bits = tt::tt_metal::MetalContext::instance().hal().get_noc_addr_node_id_bits();
            uint32_t my_x = node_id_regval & node_id_mask;
            uint32_t my_y = (node_id_regval >> node_id_bits) & node_id_mask;
            EXPECT_EQ(my_x, worker_core.x);
            EXPECT_EQ(my_y, worker_core.y);
        }
    }
    ASSERT_TRUE(mesh_device->close());
}
TEST(NOC, TensixVerifyNocIdentityTranslationTable) {
    auto arch = tt::get_arch_from_string(get_umd_arch_name());
    if (arch == tt::ARCH::BLACKHOLE || arch == tt::ARCH::QUASAR) {
        GTEST_SKIP();
    }
    std::shared_ptr<distributed::MeshDevice> mesh_device;
    ChipId id = *tt::tt_metal::MetalContext::instance().get_cluster().all_chip_ids().begin();
    const auto& dispatch_core_config = tt::tt_metal::MetalContext::instance().resolve_dispatch_core_config();
    mesh_device = distributed::MeshDevice::create_unit_mesh(
        id, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, dispatch_core_config);

    // Ping all the registers for NOC
    auto logical_grid_size = mesh_device->logical_grid_size();
    for (size_t y = 0; y < logical_grid_size.y; y++) {
        for (size_t x = 0; x < logical_grid_size.x; x++) {
            std::vector<unsigned int> x_remap = {};
            std::vector<unsigned int> y_remap = {};
            unit_tests::basic::test_noc::read_translation_table(mesh_device, CoreCoord(x, y), x_remap, y_remap);
            bool core_has_translation_error = false;
            // bottom 16 values are not remapped --> identity
            for (int x = 0; x < 16; x++) {
                EXPECT_EQ(x, x_remap[x]);
                core_has_translation_error |= (x != x_remap[x]);
            }
            // bottom 16 values are not remapped --> identity
            for (int y = 0; y < 16; y++) {
                EXPECT_EQ(y, y_remap[y]);
                core_has_translation_error |= (y != y_remap[y]);
            }
            ASSERT_FALSE(core_has_translation_error);
        }
    }
    ASSERT_TRUE(mesh_device->close());
}

namespace unit_tests::basic::test_noc {

// Data-movement kernel config: `processor`, `noc` and `noc_mode` select the Wormhole/Blackhole processor and NOC,
// and are ignored on Quasar.
DataMovementHardwareConfig make_dm_config(
    tt_metal::DataMovementProcessor processor,
    tt_metal::NOC noc,
    tt_metal::NOC_MODE noc_mode = tt_metal::NOC_MODE::DM_DEDICATED_NOC) {
    return DataMovementHardwareConfig{
        .config_1xx =
            DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = processor,
                .noc = noc,
                .noc_mode = noc_mode,
            },
    };
}

const char* const kInlineWriterKernelPath = "tests/tt_metal/tt_metal/test_kernels/dataflow/inline_writer.cpp";

// Arguments of one inline_writer.cpp kernel: it issues `num_writes` inline writes to the receiver core, starting
// with `value_to_write` at `dst_addr`, and adds 1 to the value and `dst_addr_increment` to the address after each.
struct InlineWriter {
    DataMovementHardwareConfig hw_config;
    uint32_t dst_addr;
    uint32_t value_to_write;
    uint32_t num_writes;
    uint32_t dst_addr_increment;
};

// A Metal 2.0 program with one inline_writer.cpp kernel per entry of `writers`, all on `writer_core`.
Program make_inline_writer_program(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const CoreCoord& writer_core,
    const CoreCoord& virtual_receiver_core,
    const std::vector<InlineWriter>& writers) {
    std::vector<KernelSpec> kernel_specs;
    std::vector<KernelSpecName> kernel_names;
    ProgramRunArgs run_args;
    for (size_t i = 0; i < writers.size(); i++) {
        const KernelSpecName name{"inline_writer_" + std::to_string(i)};
        kernel_names.push_back(name);
        kernel_specs.push_back(KernelSpec{
            .unique_id = name,
            .source = kInlineWriterKernelPath,
            .num_threads = 1,
            .runtime_arg_schema =
                {.runtime_arg_names =
                     {"dst_noc_x", "dst_noc_y", "dst_addr", "value_to_write", "num_writes", "dst_addr_increment"}},
            .hw_config = writers[i].hw_config,
        });
        run_args.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{
            .kernel = name,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                writer_core,
                {{"dst_noc_x", static_cast<uint32_t>(virtual_receiver_core.x)},
                 {"dst_noc_y", static_cast<uint32_t>(virtual_receiver_core.y)},
                 {"dst_addr", writers[i].dst_addr},
                 {"value_to_write", writers[i].value_to_write},
                 {"num_writes", writers[i].num_writes},
                 {"dst_addr_increment", writers[i].dst_addr_increment}}),
        });
    }
    ProgramSpec spec{
        .name = "inline_writer",
        .kernels = kernel_specs,
        .work_units = {WorkUnitSpec{
            .name = "main",
            .kernels = kernel_names,
            .target_nodes = writer_core,
        }},
    };
    Program program = Program(*mesh_device, spec);
    program.set_program_run_args(run_args);
    return program;
}

// The core the inline-write tests write to from core (0, 0): (0, 1), or (1, 0) on a device whose compute grid has a
// single row (the Quasar 2x3_DISPATCH device has a 2x1 compute grid). Empty if there is no second compute core.
std::optional<CoreCoord> pick_inline_write_receiver_core(const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
    if (grid.y >= 2) {
        return CoreCoord(0, 1);
    }
    if (grid.x >= 2) {
        return CoreCoord(1, 0);
    }
    return std::nullopt;
}

}  // namespace unit_tests::basic::test_noc

// Skip the calling test on a device whose NOC has no stream registers (Quasar).
#define SKIP_IF_NO_STREAM_REGISTERS()                                                                             \
    do {                                                                                                          \
        if (!tt::tt_metal::MetalContext::instance().hal().has_stream_registers()) {                               \
            GTEST_SKIP() << "This test reads and writes NOC stream registers, and the NOC of this architecture (" \
                         << get_umd_arch_name() << ") has none (Hal::has_stream_registers() is false).";          \
        }                                                                                                         \
    } while (0)

// Skip the calling test on a device with fewer than two compute cores (a writer and a receiver).
#define SKIP_IF_NO_INLINE_WRITE_RECEIVER_CORE(receiver_core, mesh_device)                                \
    do {                                                                                                 \
        if (!(receiver_core)) {                                                                          \
            const CoreCoord grid_ = (mesh_device)->compute_with_storage_grid_size();                     \
            GTEST_SKIP() << "Needs at least 2 compute cores (a writer and a receiver); this device has " \
                         << "a " << grid_.x << "x" << grid_.y << " compute grid.";                       \
        }                                                                                                \
    } while (0)

namespace tt::tt_metal {

// Tests that kernel can write to and read from a stream register address
// This is meant to exercise noc_inline_dw_write API
TEST_F(MeshDeviceFixture, TensixDirectedStreamRegWriteRead) {
    SKIP_IF_NO_STREAM_REGISTERS();
    CoreCoord start_core{0, 0};
    const uint32_t stream_id = 32;
    const uint32_t stream_reg = 4;

    for (const std::shared_ptr<distributed::MeshDevice>& mesh_device : this->devices_) {
        auto& cq = mesh_device->mesh_command_queue(0);
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        distributed::MeshWorkload workload;

        CoreCoord logical_grid_size = mesh_device->compute_with_storage_grid_size();
        CoreCoord end_core{logical_grid_size.x - 1, logical_grid_size.y - 1};
        CoreRange all_cores(start_core, end_core);

        const KernelSpecName KERNEL{"stream_reg_read_write"};
        KernelSpec kernel_spec{
            .unique_id = KERNEL,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/streams/stream_reg_read_write_named_args.cpp",
            .num_threads = 1,
            .runtime_arg_schema =
                {.runtime_arg_names =
                     {"target_noc_x", "target_noc_y", "stream_id", "stream_reg", "value_to_write", "l1_write_addr"}},
            .hw_config = unit_tests::basic::test_noc::make_dm_config(
                tt_metal::DataMovementProcessor::RISCV_0, tt_metal::NOC::NOC_0),
        };
        ProgramSpec spec{
            .name = "stream_reg_read_write",
            .kernels = {kernel_spec},
            .work_units = {WorkUnitSpec{
                .name = "main",
                .kernels = {KERNEL},
                .target_nodes = all_cores,
            }},
        };
        workload.add_program(device_range, Program(*mesh_device, spec));
        auto& program_ = workload.get_programs().at(device_range);

        uint32_t l1_unreserved_base = mesh_device->allocator()->get_base_allocator_addr(HalMemType::L1);
        uint32_t value_to_write = 0x1234;
        ProgramRunArgs::KernelRunArgs kernel_run_args{.kernel = KERNEL};
        for (uint32_t x = 0; x < logical_grid_size.x; x++) {
            for (uint32_t y = 0; y < logical_grid_size.y; y++) {
                CoreCoord logical_core(x, y);
                uint32_t logical_target_x = (x + 1) % logical_grid_size.x;
                uint32_t logical_target_y = (y + 1) % logical_grid_size.y;
                CoreCoord logical_target_core(logical_target_x, logical_target_y);
                CoreCoord worker_target_core = mesh_device->worker_core_from_logical_core(logical_target_core);

                AddRuntimeArgsForNode(
                    kernel_run_args.runtime_arg_values,
                    logical_core,
                    {{"target_noc_x", static_cast<uint32_t>(worker_target_core.x)},
                     {"target_noc_y", static_cast<uint32_t>(worker_target_core.y)},
                     {"stream_id", stream_id},
                     {"stream_reg", stream_reg},
                     {"value_to_write", value_to_write},
                     {"l1_write_addr", l1_unreserved_base}});

                value_to_write++;
            }
        }
        ProgramRunArgs run_args;
        run_args.kernel_run_args.push_back(std::move(kernel_run_args));
        program_.set_program_run_args(run_args);

        distributed::EnqueueMeshWorkload(cq, workload, true);

        uint32_t expected_value_to_read = 0x1234;
        for (uint32_t x = 0; x < logical_grid_size.x; x++) {
            for (uint32_t y = 0; y < logical_grid_size.y; y++) {
                CoreCoord logical_core(x, y);
                std::vector<uint32_t> readback = {0xDEADBEEF};
                slow_dispatch::ReadFromL1(*mesh_device, logical_core, l1_unreserved_base, sizeof(uint32_t), readback);
                EXPECT_EQ(readback[0], expected_value_to_read);
                expected_value_to_read++;
            }
        }
    }
}

// Test inline writes from many cores to an auto-incrementing register on one core.
TEST_F(MeshDeviceFixture, TensixIncrementStreamRegWrite) {
    SKIP_IF_NO_STREAM_REGISTERS();
    CoreCoord start_core{0, 0};
    const uint32_t stream_id = 1;

    for (const std::shared_ptr<distributed::MeshDevice>& mesh_device : this->devices_) {
        auto& cq = mesh_device->mesh_command_queue(0);
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        distributed::MeshWorkload workload;

        CoreCoord logical_grid_size = mesh_device->compute_with_storage_grid_size();
        CoreCoord end_core{logical_grid_size.x - 1, logical_grid_size.y - 1};
        CoreRange all_cores(start_core, end_core);

        // The target core sets this semaphore on all cores to signal that it is safe to send.
        const SemaphoreSpecName GO_SEMAPHORE{"go"};
        const KernelSpecName KERNEL{"stream_increment_reg_write"};
        KernelSpec kernel_spec{
            .unique_id = KERNEL,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/streams/stream_increment_reg_write.cpp",
            .num_threads = 1,
            .semaphore_bindings = {{.semaphore_spec_name = GO_SEMAPHORE, .accessor_name = "go"}},
            .runtime_arg_schema =
                {.runtime_arg_names =
                     {"target_noc_x",
                      "target_noc_y",
                      "stream_id",
                      "target_core_value",
                      "multicast_start_x",
                      "multicast_end_x",
                      "multicast_start_y",
                      "multicast_end_y",
                      "num_dests"}},
            .hw_config = unit_tests::basic::test_noc::make_dm_config(
                tt_metal::DataMovementProcessor::RISCV_0, tt_metal::NOC::NOC_0),
        };
        ProgramSpec spec{
            .name = "stream_increment_reg_write",
            .kernels = {kernel_spec},
            .semaphores = {SemaphoreSpec{.unique_id = GO_SEMAPHORE, .target_nodes = all_cores}},
            .work_units = {WorkUnitSpec{
                .name = "main",
                .kernels = {KERNEL},
                .target_nodes = all_cores,
            }},
        };
        workload.add_program(device_range, Program(*mesh_device, spec));
        auto& program_ = workload.get_programs().at(device_range);

        const uint32_t logical_target_x = 0;
        const uint32_t logical_target_y = 0;
        CoreCoord logical_target_core(logical_target_x, logical_target_y);
        CoreCoord worker_target_core = mesh_device->worker_core_from_logical_core(logical_target_core);

        auto top_left = mesh_device->virtual_core_from_logical_core({0, 0}, CoreType::WORKER);
        auto bottom_right = mesh_device->virtual_core_from_logical_core(end_core, CoreType::WORKER);

        ProgramRunArgs::KernelRunArgs kernel_run_args{.kernel = KERNEL};
        for (uint32_t x = 0; x < logical_grid_size.x; x++) {
            for (uint32_t y = 0; y < logical_grid_size.y; y++) {
                CoreCoord logical_core(x, y);

                AddRuntimeArgsForNode(
                    kernel_run_args.runtime_arg_values,
                    logical_core,
                    {{"target_noc_x", static_cast<uint32_t>(worker_target_core.x)},
                     {"target_noc_y", static_cast<uint32_t>(worker_target_core.y)},
                     {"stream_id", stream_id},
                     {"target_core_value",
                      logical_core == logical_target_core
                          ? static_cast<uint32_t>(logical_grid_size.x * logical_grid_size.y)
                          : 0u},
                     {"multicast_start_x", static_cast<uint32_t>(top_left.x)},
                     {"multicast_end_x", static_cast<uint32_t>(bottom_right.x)},
                     {"multicast_start_y", static_cast<uint32_t>(top_left.y)},
                     {"multicast_end_y", static_cast<uint32_t>(bottom_right.y)},
                     {"num_dests", static_cast<uint32_t>(all_cores.size() - 1)}});
            }
        }
        ProgramRunArgs run_args;
        run_args.kernel_run_args.push_back(std::move(kernel_run_args));
        program_.set_program_run_args(run_args);

        distributed::EnqueueMeshWorkload(cq, workload, true);
    }
}

TEST_F(MeshDeviceFixture, TensixInlineWrite4BAlignment) {
    CoreCoord writer_core{0, 0};
    uint32_t value_to_write = 39;
    for (const std::shared_ptr<distributed::MeshDevice>& mesh_device : this->devices_) {
        const auto receiver_core_opt = unit_tests::basic::test_noc::pick_inline_write_receiver_core(mesh_device);
        SKIP_IF_NO_INLINE_WRITE_RECEIVER_CORE(receiver_core_opt, mesh_device);
        const CoreCoord receiver_core = *receiver_core_opt;
        auto& cq = mesh_device->mesh_command_queue(0);
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        distributed::MeshWorkload workload;
        uint32_t receiver_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1) + 4;
        EXPECT_EQ(receiver_addr % 4, 0)
            << "Expected dest address to be 4B aligned to test noc_inline_dw_write alignment rule";
        std::vector<uint32_t> readback(sizeof(uint32_t), 0);
        slow_dispatch::WriteToL1(*mesh_device, receiver_core, receiver_addr, readback);

        CoreCoord virtual_receiver_core = mesh_device->worker_core_from_logical_core(receiver_core);

        workload.add_program(
            device_range,
            unit_tests::basic::test_noc::make_inline_writer_program(
                mesh_device,
                writer_core,
                virtual_receiver_core,
                {{.hw_config = unit_tests::basic::test_noc::make_dm_config(
                      tt_metal::DataMovementProcessor::RISCV_0, tt_metal::NOC::NOC_0),
                  .dst_addr = receiver_addr,
                  .value_to_write = value_to_write,
                  .num_writes = 1,
                  .dst_addr_increment = 0}}));

        distributed::EnqueueMeshWorkload(cq, workload, true);

        slow_dispatch::ReadFromL1(*mesh_device, receiver_core, receiver_addr, sizeof(uint32_t), readback);
        EXPECT_EQ(readback[0], value_to_write);
    }
}

// Both data movement riscs issue inline writes (on Quasar: two data-movement kernels on the same core)
TEST_F(MeshDeviceFixture, TensixInlineWriteDedicatedNoc) {
    CoreCoord writer_core{0, 0};
    uint32_t value_to_write = 39;

    for (const std::shared_ptr<distributed::MeshDevice>& mesh_device : this->devices_) {
        const auto receiver_core_opt = unit_tests::basic::test_noc::pick_inline_write_receiver_core(mesh_device);
        SKIP_IF_NO_INLINE_WRITE_RECEIVER_CORE(receiver_core_opt, mesh_device);
        const CoreCoord receiver_core = *receiver_core_opt;
        auto& cq = mesh_device->mesh_command_queue(0);
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        distributed::MeshWorkload workload;
        uint32_t first_receiver_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);
        uint32_t second_receiver_addr =
            first_receiver_addr + MetalContext::instance().hal().get_alignment(HalMemType::L1);
        // Two values, one L1 alignment apart (32 bytes on Wormhole and Blackhole).
        std::vector<uint32_t> readback(2 * (second_receiver_addr - first_receiver_addr) / sizeof(uint32_t), 0);
        slow_dispatch::WriteToL1(*mesh_device, receiver_core, first_receiver_addr, readback);

        CoreCoord virtual_receiver_core = mesh_device->worker_core_from_logical_core(receiver_core);

        workload.add_program(
            device_range,
            unit_tests::basic::test_noc::make_inline_writer_program(
                mesh_device,
                writer_core,
                virtual_receiver_core,
                {{.hw_config = unit_tests::basic::test_noc::make_dm_config(
                      tt_metal::DataMovementProcessor::RISCV_0, tt_metal::NOC::NOC_0),
                  .dst_addr = first_receiver_addr,
                  .value_to_write = value_to_write,
                  .num_writes = 1,
                  .dst_addr_increment = 0},
                 {.hw_config = unit_tests::basic::test_noc::make_dm_config(
                      tt_metal::DataMovementProcessor::RISCV_1, tt_metal::NOC::NOC_1),
                  .dst_addr = second_receiver_addr,
                  .value_to_write = value_to_write + 1,
                  .num_writes = 1,
                  .dst_addr_increment = 0}}));

        distributed::EnqueueMeshWorkload(cq, workload, true);

        slow_dispatch::ReadFromL1(
            *mesh_device, receiver_core, first_receiver_addr, readback.size() * sizeof(uint32_t), readback);
        const uint32_t second_value_idx = (second_receiver_addr - first_receiver_addr) / sizeof(uint32_t);
        EXPECT_EQ(readback[0], value_to_write);
        EXPECT_EQ(readback[second_value_idx], value_to_write + 1);
    }
}

TEST_F(MeshDeviceFixture, TensixInlineWriteDedicatedNocMisaligned) {
    CoreCoord writer_core{0, 0};
    uint32_t value_to_write = 39;
    uint32_t num_writes = 8;

    for (const std::shared_ptr<distributed::MeshDevice>& mesh_device : this->devices_) {
        const auto receiver_core_opt = unit_tests::basic::test_noc::pick_inline_write_receiver_core(mesh_device);
        SKIP_IF_NO_INLINE_WRITE_RECEIVER_CORE(receiver_core_opt, mesh_device);
        const CoreCoord receiver_core = *receiver_core_opt;
        auto& cq = mesh_device->mesh_command_queue(0);
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        distributed::MeshWorkload workload;
        uint32_t base_receiver_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1) + 4;
        std::vector<uint32_t> readback(num_writes * sizeof(uint32_t), 0);
        slow_dispatch::WriteToL1(*mesh_device, receiver_core, base_receiver_addr, readback);

        CoreCoord virtual_receiver_core = mesh_device->worker_core_from_logical_core(receiver_core);

        workload.add_program(
            device_range,
            unit_tests::basic::test_noc::make_inline_writer_program(
                mesh_device,
                writer_core,
                virtual_receiver_core,
                {{.hw_config = unit_tests::basic::test_noc::make_dm_config(
                      tt_metal::DataMovementProcessor::RISCV_0, tt_metal::NOC::NOC_0),
                  .dst_addr = base_receiver_addr,
                  .value_to_write = value_to_write,
                  .num_writes = num_writes,
                  .dst_addr_increment = sizeof(uint32_t)}}));

        distributed::EnqueueMeshWorkload(cq, workload, true);

        slow_dispatch::ReadFromL1(
            *mesh_device, receiver_core, base_receiver_addr, num_writes * sizeof(uint32_t), readback);
        uint32_t expected_value = value_to_write;
        for (int i = 0; i < num_writes; i++) {
            EXPECT_EQ(readback[i], expected_value);
            expected_value++;
        }
    }
}

// Both data movement riscs issue inline writes using the same noc
TEST_F(MeshDeviceFixture, TensixInlineWriteDynamicNoc) {
    if (this->devices_[0]->arch() == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "DM_DYNAMIC_NOC is not supported on Quasar.";
    }
    CoreCoord writer_core{0, 0};
    uint32_t value_to_write = 39;
    uint32_t num_writes_per_risc = 2;
    uint32_t num_writes_total = num_writes_per_risc * 2;
    uint32_t l1_alignment = MetalContext::instance().hal().get_alignment(HalMemType::L1);

    for (const std::shared_ptr<distributed::MeshDevice>& mesh_device : this->devices_) {
        const auto receiver_core_opt = unit_tests::basic::test_noc::pick_inline_write_receiver_core(mesh_device);
        SKIP_IF_NO_INLINE_WRITE_RECEIVER_CORE(receiver_core_opt, mesh_device);
        const CoreCoord receiver_core = *receiver_core_opt;
        auto& cq = mesh_device->mesh_command_queue(0);
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        distributed::MeshWorkload workload;
        uint32_t receiver_addr0 = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);
        uint32_t receiver_addr2 = receiver_addr0 + (num_writes_per_risc * l1_alignment);
        std::vector<uint32_t> readback(num_writes_total * l1_alignment / sizeof(uint32_t), 0);
        slow_dispatch::WriteToL1(*mesh_device, receiver_core, receiver_addr0, readback);

        CoreCoord virtual_receiver_core = mesh_device->worker_core_from_logical_core(receiver_core);

        workload.add_program(
            device_range,
            unit_tests::basic::test_noc::make_inline_writer_program(
                mesh_device,
                writer_core,
                virtual_receiver_core,
                {{.hw_config = unit_tests::basic::test_noc::make_dm_config(
                      tt_metal::DataMovementProcessor::RISCV_0,
                      tt_metal::NOC::NOC_0,
                      tt_metal::NOC_MODE::DM_DYNAMIC_NOC),
                  .dst_addr = receiver_addr0,
                  .value_to_write = value_to_write,
                  .num_writes = num_writes_per_risc,
                  .dst_addr_increment = l1_alignment},
                 {.hw_config = unit_tests::basic::test_noc::make_dm_config(
                      tt_metal::DataMovementProcessor::RISCV_1,
                      tt_metal::NOC::NOC_1,
                      tt_metal::NOC_MODE::DM_DYNAMIC_NOC),
                  .dst_addr = receiver_addr2,
                  .value_to_write = value_to_write + num_writes_per_risc,
                  .num_writes = num_writes_per_risc,
                  .dst_addr_increment = l1_alignment}}));

        distributed::EnqueueMeshWorkload(cq, workload, true);

        slow_dispatch::ReadFromL1(
            *mesh_device, receiver_core, receiver_addr0, readback.size() * sizeof(uint32_t), readback);
        // Pack the sparse values for comparison with expected_values.
        for (uint32_t i = 1; i < num_writes_total; i++) {
            readback[i] = readback[i * l1_alignment / sizeof(uint32_t)];
        }
        readback.resize(num_writes_total);
        std::vector<uint32_t> expected_values(num_writes_total);
        std::iota(expected_values.begin(), expected_values.end(), value_to_write);
        EXPECT_EQ(readback, expected_values);
    }
}

void run_local_noc_stream_reg_inc(
    MeshDispatchFixture* /*fixture*/,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const CoreCoord& core,
    const HalProgrammableCoreType& hal_programmable_core_type) {
    auto& cq = mesh_device->mesh_command_queue(0);

    // Set up program and command queue
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    // Create the kernel
    CoreType core_type = CoreType::COUNT;
    uint32_t unreserved_base_addr = 0;
    if (hal_programmable_core_type == HalProgrammableCoreType::TENSIX) {
        core_type = CoreType::WORKER;
        unreserved_base_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);
        const KernelSpecName KERNEL{"local_noc_stream_reg_inc"};
        KernelSpec kernel_spec{
            .unique_id = KERNEL,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/streams/local_noc_stream_reg_inc_named_args.cpp",
            .num_threads = 1,
            .runtime_arg_schema = {.runtime_arg_names = {"status_addr"}},
            .hw_config = unit_tests::basic::test_noc::make_dm_config(
                tt_metal::DataMovementProcessor::RISCV_0, tt_metal::NOC::NOC_0),
        };
        ProgramSpec spec{
            .name = "local_noc_stream_reg_inc",
            .kernels = {kernel_spec},
            .work_units = {WorkUnitSpec{
                .name = "main",
                .kernels = {KERNEL},
                .target_nodes = core,
            }},
        };
        Program program = Program(*mesh_device, spec);
        ProgramRunArgs run_args;
        run_args.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
            .kernel = KERNEL,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(core, {{"status_addr", unreserved_base_addr}}),
        }};
        program.set_program_run_args(run_args);
        workload.add_program(device_range, std::move(program));
    } else {
        // DRAM and ethernet kernels exist only in the Gen 1 API (DramConfig / EthernetConfig): a Metal 2.0
        // KernelSpec is a data-movement or compute kernel on a Tensix node.
        Program program = CreateProgram(*mesh_device);
        KernelHandle stream_reg_kernel;
        if (hal_programmable_core_type == HalProgrammableCoreType::DRAM) {
            core_type = CoreType::DRAM;
            unreserved_base_addr = MetalContext::instance().hal().get_dev_addr(
                HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);
            auto config = tt_metal::DramConfig{
                .noc = tt_metal::NOC::NOC_0,
            };
            stream_reg_kernel = CreateKernel(
                program,
                "tests/tt_metal/tt_metal/test_kernels/dataflow/streams/local_noc_stream_reg_inc.cpp",
                core,
                config);
        } else {
            core_type = CoreType::ETH;
            unreserved_base_addr =
                MetalContext::instance().hal().get_dev_addr(hal_programmable_core_type, HalL1MemAddrType::UNRESERVED);
            tt_metal::EthernetConfig config = {.noc = tt_metal::NOC::NOC_0};
            if (hal_programmable_core_type == HalProgrammableCoreType::ACTIVE_ETH) {
                config.eth_mode = Eth::SENDER;
            } else if (hal_programmable_core_type == HalProgrammableCoreType::IDLE_ETH) {
                config.eth_mode = Eth::IDLE;
            }
            stream_reg_kernel = CreateKernel(
                program,
                "tests/tt_metal/tt_metal/test_kernels/dataflow/streams/local_noc_stream_reg_inc.cpp",
                core,
                config);
        }
        tt_metal::SetRuntimeArgs(program, stream_reg_kernel, core, {unreserved_base_addr});
        workload.add_program(device_range, std::move(program));
    }

    uint64_t noc_addr =
        unreserved_base_addr + MetalContext::instance().hal().get_l1_noc_offset(hal_programmable_core_type);
    auto virtual_core = mesh_device->virtual_core_from_logical_core(core, core_type);
    auto cxy = tt_cxy_pair(mesh_device->get_device_ids()[0], virtual_core);
    auto& cluster = MetalContext::instance().get_cluster();

    std::vector<uint32_t> l1_buffer_data(1, static_cast<uint32_t>(-1));
    cluster.write_core(l1_buffer_data.data(), sizeof(uint32_t), cxy, noc_addr);

    distributed::EnqueueMeshWorkload(cq, workload, true);

    cluster.l1_barrier(mesh_device->get_device_ids()[0]);
    cluster.read_core(l1_buffer_data.data(), sizeof(uint32_t), cxy, noc_addr);
    switch (l1_buffer_data[0]) {
        case 0: break;
        case 1:
            GTEST_FAIL() << "Stream register STREAM_REMOTE_DEST_BUF_SIZE_REG_INDEX is not correct after initialization";
            break;
        case 2:
            GTEST_FAIL() << "Stream register STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_REG_INDEX is not correct after "
                            "initialization";
            break;
        case 3:
            GTEST_FAIL()
                << "Stream register STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_REG_INDEX is not correct after increment";
            break;
        default: GTEST_FAIL() << "Unexpected status value"; break;
    }
}

TEST_F(MeshDeviceFixture, TensixTestNocStreamRegs) {
    SKIP_IF_NO_STREAM_REGISTERS();
    auto mesh_device = this->devices_[0];

    // Get first tensix core (0,0)
    CoreCoord tensix_core(0, 0);

    run_local_noc_stream_reg_inc(this, mesh_device, tensix_core, HalProgrammableCoreType::TENSIX);
}

TEST_F(MeshDeviceFixture, ActiveEthTestNocStreamRegs) {
    auto mesh_device = this->devices_[0];
    auto* device = mesh_device->impl().get_devices()[0];

    // Skip if no active ethernet cores on this device
    if (device->get_active_ethernet_cores(true).empty()) {
        GTEST_SKIP() << "This test runs its kernel on an active ethernet core, and this device has none.";
    }

    // Get first active ethernet core
    CoreCoord eth_core = *(device->get_active_ethernet_cores(true).begin());

    run_local_noc_stream_reg_inc(this, mesh_device, eth_core, HalProgrammableCoreType::ACTIVE_ETH);
}

TEST_F(MeshDeviceFixture, IdleEthTestNocStreamRegs) {
    auto mesh_device = this->devices_[0];
    auto* device = mesh_device->impl().get_devices()[0];

    // Skip if no idle ethernet cores on this device
    if (device->get_inactive_ethernet_cores().empty()) {
        GTEST_SKIP() << "This test runs its kernel on an idle ethernet core, and this device has none.";
    }

    // Get first idle ethernet core
    CoreCoord eth_core = *(device->get_inactive_ethernet_cores().begin());

    run_local_noc_stream_reg_inc(this, mesh_device, eth_core, HalProgrammableCoreType::IDLE_ETH);
}

// Increment and read back local DRISC Stream Registers
TEST_F(BlackholeSingleCardFixture, DramKernelStreamRegInc) {
    const auto& hal = MetalContext::instance().hal();
    if (!hal.has_programmable_core_type(HalProgrammableCoreType::DRAM)) {
        GTEST_SKIP() << "DRAM programmable cores not enabled";
    }

    auto mesh_device = this->devices_[0];
    // Subchannel 0 is the syseng-owned NOC0 DRAM endpoint (no DRISC firmware); use subchannel 1.
    run_local_noc_stream_reg_inc(this, mesh_device, CoreCoord{0, 1}, HalProgrammableCoreType::DRAM);
}

// Tensix to DRISC stream register round trip DRISC test:
// writes a value to a DRISC stream register and read it back into Tensix L1
// Host validates from Tensix L1
TEST_F(BlackholeSingleCardFixture, DramKernelTensixWritesDriscStreamReg) {
    const auto& hal = MetalContext::instance().hal();
    if (!hal.has_programmable_core_type(HalProgrammableCoreType::DRAM)) {
        GTEST_SKIP() << "DRAM programmable cores not enabled";
    }

    constexpr uint32_t kTestValue = 0x1234;
    constexpr uint32_t kStreamId = 15;  // last valid DRISC stream (16 total)
    constexpr uint32_t kStreamReg = 10;

    auto mesh_device = this->devices_[0];
    auto device_range = distributed::MeshCoordinateRange(distributed::MeshCoordinate(0, 0));

    // Subchannel 0 is the syseng-owned NOC0 DRAM endpoint (no DRISC firmware); use subchannel 1.
    CoreCoord logical_core_drisc{0, 1};
    CoreCoord logical_core_tensix{0, 0};
    CoreCoord drisc_virtual = mesh_device->virtual_core_from_logical_core(logical_core_drisc, CoreType::DRAM);
    uint32_t tensix_l1_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    // Metal 2.0 program with one data-movement kernel on the Tensix core. The kernel source is shared with
    // api/test_dram_kernels.cpp and reads its arguments by position (get_compile_time_arg_val), which a KernelSpec
    // provides as compile-time varargs.
    const KernelSpecName KERNEL{"tensix_read_from_drisc"};
    KernelSpec kernel_spec{
        .unique_id = KERNEL,
        .source = "tests/tt_metal/tt_metal/test_kernels/misc/tensix_read_from_drisc.cpp",
        .num_threads = 1,
        .compiler_options = {.defines = {{"MODE_TENSIX_STREAM_REG_TO_DRISC", "1"}}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0,
                        .noc = NOC::NOC_0,
                    },
            },
    };
    kernel_spec.advanced_options.compile_time_varargs = {
        tensix_l1_addr,
        kStreamId,
        static_cast<uint32_t>(drisc_virtual.x),
        static_cast<uint32_t>(drisc_virtual.y),
        kStreamReg,
        kTestValue};
    ProgramSpec spec{
        .name = "tensix_writes_drisc_stream_reg",
        .kernels = {kernel_spec},
        .work_units = {WorkUnitSpec{
            .name = "main",
            .kernels = {KERNEL},
            .target_nodes = NodeCoord{logical_core_tensix.x, logical_core_tensix.y}}},
    };
    Program program = Program(*mesh_device, spec);
    program.set_program_run_args(ProgramRunArgs{.kernel_run_args = {{.kernel = KERNEL}}});

    distributed::MeshWorkload workload;
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload, false);
    distributed::Finish(mesh_device->mesh_command_queue(0));

    std::vector<uint32_t> result;
    slow_dispatch::ReadFromL1(
        *mesh_device, logical_core_tensix, tensix_l1_addr, sizeof(kTestValue), result, CoreType::WORKER);
    EXPECT_EQ(result[0], kTestValue);
}

// DRISC writes a value to a Tensix stream register and reads it back into DRISC L1.
// DRISC is in stream mode so it can initiate NOC transactions; host reads the
// result from DRISC L1.
TEST_F(BlackholeSingleCardFixture, DramKernelDriscWritesTensixStreamReg) {
    const auto& hal = MetalContext::instance().hal();
    if (!hal.has_programmable_core_type(HalProgrammableCoreType::DRAM)) {
        GTEST_SKIP() << "DRAM programmable cores not enabled";
    }

    constexpr uint32_t kTestValue = 0x1234;
    constexpr uint32_t kStreamId = 63;  // last valid Tensix stream (64 total)
    constexpr uint32_t kStreamReg = 10;

    auto mesh_device = this->devices_[0];
    auto device_range = distributed::MeshCoordinateRange(distributed::MeshCoordinate(0, 0));

    // Subchannel 0 is the syseng-owned NOC0 DRAM endpoint (no DRISC firmware); use subchannel 1.
    CoreCoord logical_core_drisc{0, 1};
    CoreCoord logical_core_tensix{0, 0};
    CoreCoord tensix_virtual = mesh_device->virtual_core_from_logical_core(logical_core_tensix, CoreType::WORKER);
    CoreCoord drisc_virtual = mesh_device->virtual_core_from_logical_core(logical_core_drisc, CoreType::DRAM);
    uint32_t drisc_l1_addr = hal.get_dev_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);

    // The kernel of this test runs on a DRAM (DRISC) core. DRAM kernels exist only in the Gen 1 API (DramConfig): a
    // Metal 2.0 KernelSpec is a data-movement or compute kernel on a Tensix node, so there is nothing to port this
    // to. Only Blackhole has programmable DRAM cores.
    Program program = CreateProgram(*mesh_device);
    auto kid = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/streams/stream_reg_read_write.cpp",
        logical_core_drisc,
        DramConfig{.noc = NOC::NOC_0});
    SetRuntimeArgs(
        program,
        kid,
        logical_core_drisc,
        {tensix_virtual.x, tensix_virtual.y, kStreamId, kStreamReg, kTestValue, drisc_l1_addr});

    distributed::MeshWorkload workload;
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload, false);
    distributed::Finish(mesh_device->mesh_command_queue(0));

    uint64_t read_addr = hal.get_dev_noc_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);
    std::vector<uint32_t> result(1, 0);
    MetalContext::instance().get_cluster().read_core(
        result.data(), sizeof(uint32_t), tt_cxy_pair(mesh_device->get_device_ids()[0], drisc_virtual), read_addr);
    EXPECT_EQ(result[0], kTestValue);
}

// AIHWE-6409: a host read of a RoCC command-buffer register never completes while the command FIFO is empty and can
// hang the NOC.
// Checks that Cluster::read_reg and Cluster::read_core refuse reads in that register window on Quasar tiles, and
// that a DRAM read at the same addresses, which are ordinary memory there, is allowed.
TEST_F(MeshDeviceFixture, QuasarHostReadRoccCmdBufRegisterRejectedAihwe6409) {
    if (tt::get_arch_from_string(get_umd_arch_name()) != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar-only check";
    }
    const auto& mesh_device = this->devices_.at(0);
    const auto& cluster = MetalContext::instance().get_cluster();
    const tt_cxy_pair target(
        mesh_device->get_device_ids()[0], mesh_device->worker_core_from_logical_core(CoreCoord{0, 0}));
    uint32_t value = 0;
    EXPECT_NO_THROW(cluster.read_reg(&value, target, MetalContext::instance().hal().get_noc_encoding_reg()));

    // TT_ROCC_CPU0.CMD_BUF_R.IE and TT_ROCC_CPU11.SIMPLE_CMD_BUF.MISC, the first and last windows the ticket hung on.
    for (const uint64_t rocc_reg : {0x03004000ULL, 0x0300CD40ULL}) {
        try {
            cluster.read_reg(&value, target, rocc_reg);
            ADD_FAILURE() << "read of RoCC command-buffer register " << std::hex << rocc_reg << " was not rejected";
        } catch (const std::exception& e) {
            EXPECT_NE(std::string(e.what()).find("can hang the NOC"), std::string::npos) << e.what();
        }
        try {
            cluster.read_core(&value, sizeof(value), target, rocc_reg);
            ADD_FAILURE() << "read_core of RoCC command-buffer register " << std::hex << rocc_reg
                          << " was not rejected";
        } catch (const std::exception& e) {
            EXPECT_NE(std::string(e.what()).find("can hang the NOC"), std::string::npos) << e.what();
        }
        EXPECT_NO_THROW(cluster.read_dram_vec(&value, sizeof(value), target.chip, 0, rocc_reg));
    }
}

}  // namespace tt::tt_metal

// AIHWE-6410: NOC API V1 issues legacy NIU cmdbuf traffic, which underflows the overlay's per-TR_ID transaction
// counters and hangs the RTL.
// Checks that V1 is refused on Quasar silicon and on the emulator, and allowed only on ttsim.
// Opens its own device, so the env var TT_METAL_QUASAR_NOC_API_VERSION=1 must be set for the process; without it the
// test skips.
TEST(NOC, QuasarNocApiV1OnlyOnTtsimAihwe6410) {
    if (tt::get_arch_from_string(get_umd_arch_name()) != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar-only check";
    }
    const auto& rtoptions = MetalContext::instance().rtoptions();
    if (rtoptions.get_quasar_noc_api_version() != 1 || rtoptions.get_noc_att_map().has_value()) {
        GTEST_SKIP() << "Run with TT_METAL_QUASAR_NOC_API_VERSION=1 and no TT_METAL_NOC_ATT map";
    }
    auto open_and_run_blank_kernel = []() {
        const ChipId id = *MetalContext::instance().get_cluster().all_chip_ids().begin();
        auto mesh_device = distributed::MeshDevice::create_unit_mesh(
            id,
            DEFAULT_L1_SMALL_SIZE,
            DEFAULT_TRACE_REGION_SIZE,
            1,
            MetalContext::instance().resolve_dispatch_core_config());
        const KernelSpecName kernel{"blank"};
        const NodeCoord node{CoreCoord{0, 0}};
        ProgramSpec spec{
            .name = "noc_api_v1",
            .kernels = {KernelSpec{
                .unique_id = kernel,
                .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
                .num_threads = 1,
                .hw_config = DataMovementHardwareConfig{},
            }},
            .work_units = {WorkUnitSpec{.name = "main", .kernels = {kernel}, .target_nodes = node}},
        };
        Program program(*mesh_device, spec);
        distributed::MeshWorkload workload;
        const distributed::MeshCoordinate zero_coord(0, 0);
        workload.add_program(distributed::MeshCoordinateRange(zero_coord, zero_coord), std::move(program));
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), workload, true);
        mesh_device->close();
    };
    const bool on_ttsim = rtoptions.is_ttsim_simulator();
    if (!on_ttsim) {
        try {
            open_and_run_blank_kernel();
            ADD_FAILURE() << "NOC API V1 was not refused off ttsim";
        } catch (const std::exception& e) {
            EXPECT_NE(std::string(e.what()).find("is supported only on ttsim"), std::string::npos) << e.what();
        }
    } else {
        EXPECT_NO_THROW(open_and_run_blank_kernel());
    }
}
