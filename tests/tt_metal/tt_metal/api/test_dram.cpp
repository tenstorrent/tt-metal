// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <fmt/base.h>
#include <cstddef>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-logger/tt-logger.hpp>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <variant>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt_stl/assert.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "mesh_dispatch_fixture.hpp"
#include "gtest/gtest.h"
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-umd/types/xy_pair.hpp>
#include "distributed/mesh_device_impl.hpp"
#include <tt-metalium/workload/specification/program_spec.hpp>

using namespace tt;

namespace tt::tt_metal {

namespace unit_tests_common::dram::test_dram {
struct DRAMConfig {
    using CfgVariant = std::variant<tt_metal::DataMovementConfig, tt_metal::EthernetConfig>;

    static constexpr size_t k_KernelCfgDM = 0;
    static constexpr size_t k_KernelCfgETH = 1;

    // CoreRange, Kernel, dram_buffer_size
    CoreRange core_range;
    std::string kernel_file;
    std::uint32_t dram_buffer_size;
    std::uint32_t l1_buffer_addr;
    CfgVariant kernel_cfg;
};

tt::tt_metal::KernelHandle CreateKernelFromVariant(tt::tt_metal::Program& program, DRAMConfig cfg) {
    tt::tt_metal::KernelHandle kernel;
    std::visit(
        [&](auto&& cfg_variant) {
            using T = std::decay_t<decltype(cfg_variant)>;
            if constexpr (
                std::is_same_v<T, tt::tt_metal::EthernetConfig> ||
                std::is_same_v<T, tt::tt_metal::DataMovementConfig>) {
                kernel = tt_metal::CreateKernel(program, cfg.kernel_file, cfg.core_range, cfg_variant);
            }
        },
        cfg.kernel_cfg);
    return kernel;
}

bool dram_single_core_db(
    tt::tt_metal::MeshDispatchFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    CoreCoord core = {0, 0};

    uint32_t single_tile_size = 2 * 1024;
    uint32_t num_tiles = 256;
    uint32_t dram_buffer_size_bytes = single_tile_size * num_tiles;

    // L1 buffer is double buffered
    // We read and write total_l1_buffer_size_tiles / 2 tiles from and to DRAM
    uint32_t l1_buffer_addr = 400 * 1024;
    uint32_t total_l1_buffer_size_tiles = num_tiles / 2;
    TT_FATAL(total_l1_buffer_size_tiles % 2 == 0, "Error");
    uint32_t total_l1_buffer_size_bytes = total_l1_buffer_size_tiles * single_tile_size;

    distributed::DeviceLocalBufferConfig dram_config{
        .page_size = dram_buffer_size_bytes, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::ReplicatedBufferConfig buffer_config{.size = dram_buffer_size_bytes};

    auto input_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
    uint32_t input_dram_buffer_addr = input_dram_buffer->address();

    auto output_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
    uint32_t output_dram_buffer_addr = output_dram_buffer->address();

    const KernelSpecName kernel_name{"dram_copy_db"};
    KernelSpec dram_copy_kernel_spec{
        .unique_id = kernel_name,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/dram_copy_db.cpp",
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"dram_buffer_src_addr_base",
                  "dram_src_bank_id",
                  "dram_buffer_dst_addr_base",
                  "dram_dst_bank_id",
                  "dram_buffer_size",
                  "num_tiles",
                  "l1_buffer_addr",
                  "l1_buffer_size_tiles",
                  "l1_buffer_size_bytes"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default}},
    };
    WorkUnitSpec work_unit{
        .name = "dram_copy_db_wu",
        .kernels = {kernel_name},
        .target_nodes = core,
    };
    ProgramSpec spec{
        .name = "dram_copy_db",
        .kernels = {dram_copy_kernel_spec},
        .work_units = {work_unit},
    };
    Program program = Program(*mesh_device, spec);

    std::vector<uint32_t> input_vec = create_random_vector_of_bfloat16(
        dram_buffer_size_bytes, 100, std::chrono::system_clock::now().time_since_epoch().count());
    fixture->WriteBuffer(mesh_device, input_dram_buffer, input_vec);

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = kernel_name,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            core,
            {{"dram_buffer_src_addr_base", input_dram_buffer_addr},
             {"dram_src_bank_id", 0u},
             {"dram_buffer_dst_addr_base", output_dram_buffer_addr},
             {"dram_dst_bank_id", 0u},
             {"dram_buffer_size", dram_buffer_size_bytes},
             {"num_tiles", num_tiles},
             {"l1_buffer_addr", l1_buffer_addr},
             {"l1_buffer_size_tiles", total_l1_buffer_size_tiles},
             {"l1_buffer_size_bytes", total_l1_buffer_size_bytes}}),
    }};
    program.set_program_run_args(run_args);
    workload.add_program(device_range, std::move(program));

    fixture->RunProgram(mesh_device, workload);

    std::vector<uint32_t> result_vec;
    fixture->ReadBuffer(mesh_device, output_dram_buffer, result_vec);

    return input_vec == result_vec;
}

// Metal 2.0 (ProgramSpec) version of dram_single_core for Tensix data movement; pre_allocated additionally aliases
// the DRAM buffers at their existing addresses. cfg.kernel_cfg must hold a DataMovementConfig: its processor and
// noc select the WH/BH (config_1xx) data movement processor.
bool dram_single_core_m2(
    tt::tt_metal::MeshDispatchFixture* fixture,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const DRAMConfig& cfg,
    bool pre_allocated,
    bool skip_finish) {
    std::vector<uint32_t> src_vec = create_random_vector_of_bfloat16(
        cfg.dram_buffer_size, 100, std::chrono::system_clock::now().time_since_epoch().count());

    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    distributed::DeviceLocalBufferConfig dram_config{
        .page_size = cfg.dram_buffer_size, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::ReplicatedBufferConfig buffer_config{.size = cfg.dram_buffer_size};

    auto input_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
    uint32_t input_dram_buffer_addr = input_dram_buffer->address();
    auto output_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
    uint32_t output_dram_buffer_addr = output_dram_buffer->address();
    // As in the Gen 1 test, the original buffers stay alive while the pre-allocated ones alias their addresses.
    // Reassigning would free the original allocation and leave the aliasing buffers pointing at released DRAM.
    std::shared_ptr<distributed::MeshBuffer> input_pre_allocated_buffer;
    std::shared_ptr<distributed::MeshBuffer> output_pre_allocated_buffer;
    if (pre_allocated) {
        input_pre_allocated_buffer =
            distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get(), input_dram_buffer_addr);
        EXPECT_EQ(input_dram_buffer_addr, input_pre_allocated_buffer->address());
        output_pre_allocated_buffer =
            distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get(), output_dram_buffer_addr);
        EXPECT_EQ(output_dram_buffer_addr, output_pre_allocated_buffer->address());
    }
    auto& input_for_io = pre_allocated ? input_pre_allocated_buffer : input_dram_buffer;
    auto& output_for_io = pre_allocated ? output_pre_allocated_buffer : output_dram_buffer;

    log_info(tt::LogTest, "Creating kernel at {}", cfg.core_range.str());
    log_info(tt::LogTest, "Input DRAM Address  = {:#x}", input_dram_buffer_addr);
    log_info(tt::LogTest, "Output DRAM Address = {:#x}", output_dram_buffer_addr);
    log_info(tt::LogTest, "L1 Buffer Address   = {:#x}", cfg.l1_buffer_addr);

    const NodeCoord node = cfg.core_range.start_coord;
    const auto& dm_cfg = std::get<tt_metal::DataMovementConfig>(cfg.kernel_cfg);
    const KernelSpecName kernel_name{"dram_copy"};
    KernelSpec kernel_spec{
        .unique_id = kernel_name,
        .source = cfg.kernel_file,
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"l1_buffer_addr",
                  "dram_buffer_src_addr",
                  "dram_src_bank_id",
                  "dram_buffer_dst_addr",
                  "dram_dst_bank_id",
                  "dram_buffer_size"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = dm_cfg.processor, .noc = dm_cfg.noc}},
    };
    WorkUnitSpec work_unit{
        .name = "dram_copy_wu",
        .kernels = {kernel_name},
        .target_nodes = node,
    };
    ProgramSpec spec{
        .name = "dram_copy",
        .kernels = {kernel_spec},
        .work_units = {work_unit},
    };
    Program program = Program(*mesh_device, spec);

    fixture->WriteBuffer(mesh_device, input_for_io, src_vec);

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = kernel_name,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            node,
            {{"l1_buffer_addr", cfg.l1_buffer_addr},
             {"dram_buffer_src_addr", input_dram_buffer_addr},
             {"dram_src_bank_id", 0u},
             {"dram_buffer_dst_addr", output_dram_buffer_addr},
             {"dram_dst_bank_id", 0u},
             {"dram_buffer_size", cfg.dram_buffer_size}}),
    }};
    program.set_program_run_args(run_args);
    workload.add_program(device_range, std::move(program));

    fixture->RunProgram(mesh_device, workload, skip_finish);

    std::vector<uint32_t> result_vec(cfg.dram_buffer_size / sizeof(uint32_t));
    fixture->ReadBuffer(mesh_device, output_for_io, result_vec);

    return result_vec == src_vec;
}

bool dram_single_core(
    tt::tt_metal::MeshDispatchFixture* fixture,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const DRAMConfig& cfg) {
    std::vector<uint32_t> src_vec = create_random_vector_of_bfloat16(
        cfg.dram_buffer_size, 100, std::chrono::system_clock::now().time_since_epoch().count());

    // Create a program
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    tt_metal::Program program = tt_metal::CreateProgram(*mesh_device);
    workload.add_program(device_range, std::move(program));
    auto& program_ = workload.get_programs().at(device_range);

    distributed::DeviceLocalBufferConfig dram_config{
        .page_size = cfg.dram_buffer_size, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::ReplicatedBufferConfig buffer_config{.size = cfg.dram_buffer_size};

    auto input_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
    uint32_t input_dram_buffer_addr = input_dram_buffer->address();

    auto output_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
    uint32_t output_dram_buffer_addr = output_dram_buffer->address();

    log_info(tt::LogTest, "Creating kernel at {}", cfg.core_range.str());
    log_info(tt::LogTest, "Input DRAM Address  = {:#x}", input_dram_buffer_addr);
    log_info(tt::LogTest, "Output DRAM Address = {:#x}", output_dram_buffer_addr);
    log_info(tt::LogTest, "L1 Buffer Address   = {:#x}", cfg.l1_buffer_addr);
    // Create the kernel
    tt::tt_metal::KernelHandle kernel = CreateKernelFromVariant(program_, cfg);

    fixture->WriteBuffer(mesh_device, input_dram_buffer, src_vec);

    tt_metal::SetRuntimeArgs(
        program_,
        kernel,
        cfg.core_range,
        {cfg.l1_buffer_addr,
         input_dram_buffer_addr,
         (std::uint32_t)0,
         output_dram_buffer_addr,
         (std::uint32_t)0,
         cfg.dram_buffer_size});

    fixture->RunProgram(mesh_device, workload, true);

    std::vector<uint32_t> result_vec(cfg.dram_buffer_size / sizeof(uint32_t));
    fixture->ReadBuffer(mesh_device, output_dram_buffer, result_vec);

    return result_vec == src_vec;
}
}  // namespace unit_tests_common::dram::test_dram

TEST_F(MeshDispatchFixture, TensixDRAMLoopbackSingleCore) {
    constexpr uint32_t buffer_size = 2 * 1024 * 25;

    unit_tests_common::dram::test_dram::DRAMConfig dram_test_config = {
        .core_range = {{0, 0}, {0, 0}},
        .kernel_file = "tests/tt_metal/tt_metal/test_kernels/dataflow/dram_copy_named_args.cpp",
        .dram_buffer_size = buffer_size,
        .l1_buffer_addr = 400 * 1024,
        .kernel_cfg =
            tt::tt_metal::DataMovementConfig{
                .processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = tt_metal::NOC::RISCV_0_default},
    };
    for (const auto& mesh_device : devices_) {
        ASSERT_TRUE(unit_tests_common::dram::test_dram::dram_single_core_m2(
            this, mesh_device, dram_test_config, /*pre_allocated=*/false, /*skip_finish=*/true));
    }
}

TEST_F(MeshDispatchFixture, TensixDRAMLoopbackSingleCorePreAllocated) {
    constexpr uint32_t buffer_size = 2 * 1024 * 25;
    unit_tests_common::dram::test_dram::DRAMConfig dram_test_config = {
        .core_range = {{0, 0}, {0, 0}},
        .kernel_file = "tests/tt_metal/tt_metal/test_kernels/dataflow/dram_copy_named_args.cpp",
        .dram_buffer_size = buffer_size,
        .l1_buffer_addr = 400 * 1024,
        .kernel_cfg =
            tt::tt_metal::DataMovementConfig{
                .processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = tt_metal::NOC::RISCV_0_default},
    };
    for (const auto& mesh_device : devices_) {
        ASSERT_TRUE(unit_tests_common::dram::test_dram::dram_single_core_m2(
            this, mesh_device, dram_test_config, /*pre_allocated=*/true, /*skip_finish=*/false));
    }
}

TEST_F(MeshDispatchFixture, TensixDRAMLoopbackSingleCoreDB) {
    if (!this->IsSlowDispatch()) {
        log_info(tt::LogTest, "This test is only supported in slow dispatch mode");
        GTEST_SKIP();
    }
    for (const auto& mesh_device : devices_) {
        ASSERT_TRUE(unit_tests_common::dram::test_dram::dram_single_core_db(this, mesh_device));
    }
}

TEST_F(MeshDispatchFixture, ActiveEthDRAMLoopbackSingleCore) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Skipped on Quasar: Quasar has no ethernet cores.";
    }
    if (not this->slow_dispatch_) {
        GTEST_SKIP() << "fast dispatch to active ethernet has been removed";
    }
    constexpr uint32_t buffer_size = 2 * 1024 * 25;

    unit_tests_common::dram::test_dram::DRAMConfig dram_test_config = {
        .core_range = {{0, 0}, {0, 0}},
        .kernel_file = "tests/tt_metal/tt_metal/test_kernels/dataflow/dram_copy.cpp",
        .dram_buffer_size = buffer_size,
        .l1_buffer_addr = tt::align(
            tt::tt_metal::hal::get_erisc_l1_unreserved_base(),
            MetalContext::instance().hal().get_alignment(HalMemType::DRAM)),
        .kernel_cfg = tt_metal::EthernetConfig{},
    };

    for (const auto& mesh_device : devices_) {
        auto* device = mesh_device->impl().get_devices()[0];
        for (auto active_eth_core : device->get_active_ethernet_cores(true)) {
            log_info(tt::LogTest, "Active Eth Loopback. Logical core {}", active_eth_core.str());
            dram_test_config.core_range = {active_eth_core, active_eth_core};
            const auto erisc_count = tt::tt_metal::MetalContext::instance().hal().get_num_risc_processors(
                HalProgrammableCoreType::ACTIVE_ETH);
            for (uint32_t erisc_idx = 0; erisc_idx < erisc_count; ++erisc_idx) {
                log_info(tt::LogTest, "Active Eth DM{} Loopback. Logical core {}", erisc_idx, active_eth_core.str());
                dram_test_config.kernel_cfg = tt_metal::EthernetConfig{
                    .eth_mode = Eth::RECEIVER,
                    .noc = static_cast<tt_metal::NOC>(erisc_idx),
                    .processor = static_cast<DataMovementProcessor>(erisc_idx)};
                ASSERT_TRUE(unit_tests_common::dram::test_dram::dram_single_core(this, mesh_device, dram_test_config));
            }
        }
    }
}

TEST_F(MeshDispatchFixture, IdleEthDRAMLoopbackSingleCore) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Skipped on Quasar: Quasar has no ethernet cores.";
    }
    constexpr uint32_t buffer_size = 2 * 1024 * 25;

    if (!this->IsSlowDispatch()) {
        log_info(tt::LogTest, "This test is only supported in slow dispatch mode");
        GTEST_SKIP();
    }

    unit_tests_common::dram::test_dram::DRAMConfig dram_test_config = {
        .core_range = {{0, 0}, {0, 0}},  // Set below
        .kernel_file = "tests/tt_metal/tt_metal/test_kernels/dataflow/dram_copy.cpp",
        .dram_buffer_size = buffer_size,
        .l1_buffer_addr = tt::align(
            tt::tt_metal::hal::get_erisc_l1_unreserved_base(),
            MetalContext::instance().hal().get_alignment(HalMemType::DRAM)),
        .kernel_cfg = tt_metal::EthernetConfig{},
    };

    for (const auto& mesh_device : devices_) {
        auto* device = mesh_device->impl().get_devices()[0];
        for (auto idle_eth_core : device->get_inactive_ethernet_cores()) {
            log_info(tt::LogTest, "Single Idle Eth Loopback. Logical core {}", idle_eth_core.str());
            dram_test_config.core_range = {idle_eth_core, idle_eth_core};
            const auto erisc_count =
                tt::tt_metal::MetalContext::instance().hal().get_num_risc_processors(HalProgrammableCoreType::IDLE_ETH);
            for (uint32_t erisc_idx = 0; erisc_idx < erisc_count; ++erisc_idx) {
                log_info(tt::LogTest, "Single Idle Eth DM{} Loopback. Logical core {}", erisc_idx, idle_eth_core.str());
                dram_test_config.kernel_cfg = tt_metal::EthernetConfig{
                    .eth_mode = Eth::IDLE,
                    .noc = static_cast<tt_metal::NOC>(erisc_idx),
                    .processor = static_cast<DataMovementProcessor>(erisc_idx)};
                ASSERT_TRUE(unit_tests_common::dram::test_dram::dram_single_core(this, mesh_device, dram_test_config));
            }
        }
    }
}

// This test will hang on BH when both nocs use the same DRAM endpoint due to SYS-1419, hang can be reproduced by
// increasing `num_iterations` DRAM arbiter seems to drop requests from one noc when both nocs are issuing requests to
// the same DRAM endpoint at a fast rate.
// This test should be kept to facilitate getting a scandump for root-causing SYS-1419 but keep it DISABLED so it
// doesn't run on CI
TEST_F(MeshDispatchFixture, DISABLED_TensixLoopDRAMReadSingleCoreBothProcessors) {
    if (this->arch_ != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "This test has hardcoded parameters for Blackhole to repro hang described in SYS-1419";
    }
    auto mesh_device = devices_.at(0);
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    const NodeCoord core{0, 0};

    const uint32_t l1_address = mesh_device->allocator()->get_base_allocator_addr(HalMemType::L1);
    const uint32_t num_drams = mesh_device->num_dram_channels();

    constexpr uint32_t page_size = 2048;
    constexpr uint32_t num_iterations = 100;

    const uint32_t brisc_base_addr = 8519744;
    uint32_t ncrisc_base_addr = MetalContext::instance().hal().get_dev_addr(HalDramMemAddrType::UNRESERVED);

    uint32_t brisc_num_pages_to_read = 43264;
    uint32_t ncrisc_num_pages_to_read = ((brisc_base_addr - ncrisc_base_addr) / page_size) * num_drams;

    // Metal 2.0 program: the same kernel on both data-movement processors of the core, each on its own NOC, each
    // reading its own interleaved DRAM region (all banks) into the same L1 address.
    const KernelSpecName BRISC_KERNEL{"brisc_reader"};
    const KernelSpecName NCRISC_KERNEL{"ncrisc_reader"};
    auto make_kernel_spec = [](const KernelSpecName& name, DataMovementProcessor processor, NOC noc) {
        return KernelSpec{
            .unique_id = name,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/dram_arbiter_hang.cpp",
            .num_threads = 1,
            .runtime_arg_schema =
                {.runtime_arg_names =
                     {"bank_base_address",
                      "page_size",
                      "dst_l1_addr",
                      "num_pages_to_read",
                      "num_iterations",
                      "num_dram_banks"}},
            .hw_config =
                DataMovementHardwareConfig{
                    .config_1xx =
                        DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = processor,
                            .noc = noc,
                        },
                },
        };
    };
    ProgramSpec spec{
        .name = "dram_arbiter_hang",
        .kernels =
            {make_kernel_spec(BRISC_KERNEL, DataMovementProcessor::RISCV_0, NOC::RISCV_0_default),
             make_kernel_spec(NCRISC_KERNEL, DataMovementProcessor::RISCV_1, NOC::RISCV_1_default)},
        .work_units = {WorkUnitSpec{
            .name = "main", .kernels = {BRISC_KERNEL, NCRISC_KERNEL}, .target_nodes = core}},
    };
    workload.add_program(device_range, Program(*mesh_device, spec));
    auto& program_ = workload.get_programs().at(device_range);

    auto make_run_args = [&](const KernelSpecName& name, uint32_t base_addr, uint32_t num_pages) {
        return ProgramRunArgs::KernelRunArgs{
            .kernel = name,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                core,
                {{"bank_base_address", base_addr},
                 {"page_size", page_size},
                 {"dst_l1_addr", l1_address},
                 {"num_pages_to_read", num_pages},
                 {"num_iterations", num_iterations},
                 {"num_dram_banks", num_drams}}),
        };
    };
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        make_run_args(BRISC_KERNEL, brisc_base_addr, brisc_num_pages_to_read),
        make_run_args(NCRISC_KERNEL, ncrisc_base_addr, ncrisc_num_pages_to_read)};
    program_.set_program_run_args(run_args);

    this->RunProgram(mesh_device, workload);
}
}  // namespace tt::tt_metal
