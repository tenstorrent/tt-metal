// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/vocabulary/core_coord.hpp>
#include "distributed/mesh_device_impl.hpp"
#include "llrt/core_descriptor.hpp"
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <exception>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include "tt-metalium/workload/specification/compute_modes.hpp"
#include "compile_program_with_kernel_path_env_var_fixture.hpp"
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "impl/dispatch/dispatch_core_common.hpp"
#include "mesh_dispatch_fixture.hpp"
#include "gtest/gtest.h"
#include <tt-metalium/workload/program.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <filesystem>
#include <utility>

namespace tt::tt_metal {

using namespace tt;

namespace test_kernel_creation_ns {

// A data-movement kernel that takes no arguments and compiles for every architecture.
const char* const kBlankDmKernelPath = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp";

// `processor` and `noc` select the Wormhole/Blackhole processor and NOC, and are ignored on Quasar.
DataMovementHardwareConfig make_dm_config(DataMovementProcessor processor, NOC noc) {
    return DataMovementHardwareConfig{
        .config_1xx =
            DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = processor,
                .noc = noc,
            },
    };
}

// A Metal 2.0 ProgramSpec with a single data-movement kernel on `nodes`.
ProgramSpec make_single_dm_kernel_spec(
    std::variant<std::filesystem::path, KernelSpec::SourceCode> source,
    const Nodes& nodes,
    DataMovementProcessor processor,
    NOC noc) {
    const KernelSpecName KERNEL{"kernel"};
    return ProgramSpec{
        .name = "kernel_creation",
        .kernels = {KernelSpec{
            .unique_id = KERNEL,
            .source = std::move(source),
            .num_threads = 1,
            .hw_config = make_dm_config(processor, noc),
        }},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {KERNEL}, .target_nodes = nodes}},
    };
}

}  // namespace test_kernel_creation_ns

// Ensures we can successfully create kernels on available compute grid
TEST_F(MeshDispatchFixture, TensixCreateKernelsOnComputeCores) {
    for (const auto& mesh_device : this->devices_) {
        CoreCoord compute_grid = mesh_device->compute_with_storage_grid_size();
        EXPECT_NO_THROW(Program(
            *mesh_device,
            test_kernel_creation_ns::make_single_dm_kernel_spec(
                test_kernel_creation_ns::kBlankDmKernelPath,
                CoreRange(CoreCoord(0, 0), CoreCoord(compute_grid.x - 1, compute_grid.y - 1)),
                tt_metal::DataMovementProcessor::RISCV_0,
                tt_metal::NOC::RISCV_0_default)););
    }
}

TEST_F(MeshDispatchFixture, DISABLED_TensixIdleEthCreateKernelsOnDispatchCores) {
    if (this->IsSlowDispatch()) {
        GTEST_SKIP() << "This test is only supported in fast dispatch mode";
    }
    for (const auto& mesh_device : this->devices_) {
        const auto& dispatch_core_config = mesh_device->impl().metal_context().get_dispatch_core_config();
        CoreType dispatch_core_type = get_core_type_from_config(dispatch_core_config);
        auto& env_impl = mesh_device->impl().metal_env();
        std::vector<CoreCoord> dispatch_cores = tt::get_logical_dispatch_cores(
            env_impl, mesh_device->get_device_ids()[0], mesh_device->num_hw_cqs(), dispatch_core_config);
        std::set<CoreRange> dispatch_core_ranges;
        for (CoreCoord core : dispatch_cores) {
            dispatch_core_ranges.emplace(core);
        }
        CoreRangeSet dispatch_core_range_set(dispatch_core_ranges);
        if (dispatch_core_type == CoreType::WORKER) {
            EXPECT_ANY_THROW(Program(
                                 *mesh_device,
                                 test_kernel_creation_ns::make_single_dm_kernel_spec(
                                     test_kernel_creation_ns::kBlankDmKernelPath,
                                     dispatch_core_range_set,
                                     tt_metal::DataMovementProcessor::RISCV_0,
                                     tt_metal::NOC::RISCV_0_default)););
        } else if (dispatch_core_type == CoreType::ETH) {
            // Ethernet kernels exist only in the Gen 1 API (EthernetConfig): a Metal 2.0 KernelSpec is a
            // data-movement or compute kernel on a Tensix node. Only Wormhole has ethernet dispatch cores.
            distributed::MeshWorkload workload;
            auto zero_coord = distributed::MeshCoordinate(0, 0);
            auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
            tt_metal::Program program = CreateProgram(*mesh_device);
            workload.add_program(device_range, std::move(program));
            auto& program_ = workload.get_programs().at(device_range);
            EXPECT_ANY_THROW(tt_metal::CreateKernel(
                                 program_,
                                 "tests/tt_metal/tt_metal/test_kernels/device_print/erisc_print.cpp",
                                 CoreRangeSet(dispatch_core_range_set),
                                 EthernetConfig{.eth_mode = Eth::IDLE, .noc = tt_metal::NOC::NOC_0}););
        }
    }
}

TEST_F(CompileProgramWithKernelPathEnvVarFixture, TensixKernelUnderMetalRootDir) {
    const std::string& kernel_file = test_kernel_creation_ns::kBlankDmKernelPath;
    create_kernel(kernel_file);
    this->program_->impl().compile(&this->device());
}

TEST_F(CompileProgramWithKernelPathEnvVarFixture, TensixKernelUnderKernelRootDir) {
    const std::string& orig_kernel_file = test_kernel_creation_ns::kBlankDmKernelPath;
    const std::string& new_kernel_file = "tests/tt_metal/tt_metal/test_kernels/dataflow/new_kernel.cpp";
    this->setup_kernel_dir(orig_kernel_file, new_kernel_file);
    this->create_kernel(new_kernel_file);
    this->program_->impl().compile(&this->device());
    this->cleanup_kernel_dir();
}

TEST_F(CompileProgramWithKernelPathEnvVarFixture, TensixKernelUnderMetalRootDirAndKernelRootDir) {
    const std::string& kernel_file = test_kernel_creation_ns::kBlankDmKernelPath;
    this->setup_kernel_dir(kernel_file, kernel_file);
    this->create_kernel(kernel_file);
    this->program_->impl().compile(&this->device());
    this->cleanup_kernel_dir();
}

TEST_F(CompileProgramWithKernelPathEnvVarFixture, TensixNonExistentKernel) {
    const std::string& kernel_file = "tests/tt_metal/tt_metal/test_kernels/dataflow/non_existent_kernel.cpp";
    EXPECT_THROW(
        {
            this->create_kernel(kernel_file);
            this->program_->impl().compile(&this->device());
        },
        std::exception);
}

TEST_F(MeshDispatchFixture, TensixKernelMetaSourceCodeShowsInlineSource) {
    const std::string kernel_file = test_kernel_creation_ns::kBlankDmKernelPath;
    const std::string inline_source = "void kernel_main() {}";
    const std::string kernel_name = "kernel";

    auto file_program = Program(
        *this->devices_[0],
        test_kernel_creation_ns::make_single_dm_kernel_spec(
            std::filesystem::path(kernel_file),
            NodeCoord{0, 0},
            DataMovementProcessor::RISCV_0,
            NOC::RISCV_0_default));

    auto inline_program = Program(
        *this->devices_[0],
        test_kernel_creation_ns::make_single_dm_kernel_spec(
            KernelSpec::SourceCode{inline_source},
            NodeCoord{0, 0},
            DataMovementProcessor::RISCV_1,
            NOC::RISCV_1_default));

    auto file_kernel = file_program.impl().get_kernel_by_spec_name(kernel_name);
    auto inline_kernel = inline_program.impl().get_kernel_by_spec_name(kernel_name);

    auto file_meta = file_kernel->meta(nullptr);
    auto inline_meta = inline_kernel->meta(nullptr);

    EXPECT_EQ(inline_meta.source, "Inline source")
        << "SOURCE_CODE kernels should report 'Inline source' in metadata, not the raw source code";

    EXPECT_EQ(file_meta.source, kernel_file) << "FILE_PATH kernels should report their file path in metadata";
}

// Unit test for Kernel::compute_hash() - tests that a different unpack mode produces a different hash
TEST_F(CompileProgramWithKernelPathEnvVarFixture, TensixTestDifferentUnpackToDestModeShouldProduceDifferentHashes) {
    const NodeCoord node{0, 0};
    const DFBSpecName INPUT_DFB{"input"};
    const DFBSpecName OUTPUT_DFB{"output"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const uint32_t single_tile_size = tt::tile_size(tt::DataFormat::Float32);

    // A reader -> compute -> writer program; the compute kernel unpacks its input DFB in `unpack_modes`.
    // The kernels are only hashed here, never compiled or run.
    auto make_program = [&](const ComputeHardwareConfig::ComputeUnpackModes& unpack_modes) {
        ProgramSpec spec{
            .name = "unpack_mode_hash",
            .kernels =
                {KernelSpec{
                     .unique_id = READER,
                     .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary_push_n_2_0.cpp",
                     .num_threads = 1,
                     .dfb_bindings = {ProducerOf(INPUT_DFB, "out")},
                     .runtime_arg_schema =
                         {.runtime_arg_names =
                              {"src_addr", "src_dram_bank_id", "num_tiles", "ublock_size_tiles", "reader_only"}},
                     .hw_config =
                         test_kernel_creation_ns::make_dm_config(DataMovementProcessor::RISCV_1, NOC::RISCV_1_default),
                 },
                 KernelSpec{
                     .unique_id = WRITER,
                     .source =
                         "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_writer_unary_2_0.cpp",
                     .num_threads = 1,
                     .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "in")},
                     .runtime_arg_schema =
                         {.runtime_arg_names = {"dst_addr", "dst_bank_id", "num_tiles", "dram_page_stride"}},
                     .hw_config =
                         test_kernel_creation_ns::make_dm_config(DataMovementProcessor::RISCV_0, NOC::RISCV_0_default),
                 },
                 KernelSpec{
                     .unique_id = COMPUTE,
                     .source = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_2_0.cpp",
                     .dfb_bindings =
                         {ConsumerOf(INPUT_DFB, "in"), ProducerOf(OUTPUT_DFB, "out")},
                     .compile_time_args = {{"per_core_tile_cnt", 1u}},
                     // The input DFB holds 32-bit data, which can only be unpacked to a 32-bit dest.
                     .hw_config =
                         ComputeHardwareConfig{.enable_32_bit_dest = true, .unpack_modes = unpack_modes},
                 }},
            .dataflow_buffers =
                {DataflowBufferSpec{
                     .unique_id = INPUT_DFB,
                     .entry_size = single_tile_size,
                     .num_entries = 2,
                     .data_format_metadata = tt::DataFormat::Float32,
                 },
                 DataflowBufferSpec{
                     .unique_id = OUTPUT_DFB,
                     .entry_size = single_tile_size,
                     .num_entries = 2,
                     .data_format_metadata = tt::DataFormat::Float32,
                 }},
            .work_units = {WorkUnitSpec{
                .name = "main",
                .kernels = {READER, WRITER, COMPUTE},
                .target_nodes = node,
            }},
        };
        return Program(this->device(), spec);
    };

    // Default unpack mode for the input DFB, and the input DFB unpacked to dest
    auto program_default = make_program({{INPUT_DFB, UnpackMode::UnpackToSrc}});
    auto program_to_dest = make_program({{INPUT_DFB, UnpackMode::UnpackToDest}});

    // Get the compute kernels from programs
    auto kernel_default = program_default.impl().get_kernel_by_spec_name(COMPUTE.get());
    auto kernel_to_dest = program_to_dest.impl().get_kernel_by_spec_name(COMPUTE.get());

    // Direct hash comparison - this tests the actual Kernel::compute_hash() method
    auto hash_default = kernel_default->compute_hash();
    auto hash_to_dest = kernel_to_dest->compute_hash();

    // The hashes should be different across two kernels due to the difference in unpack mode
    EXPECT_NE(hash_default, hash_to_dest) << "The unpack mode is not accounted for in Kernel::compute_hash()";
}

}  // namespace tt::tt_metal
