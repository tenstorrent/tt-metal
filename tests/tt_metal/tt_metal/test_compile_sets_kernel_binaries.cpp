// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common/device_fixture.hpp"

#include <enchantum/enchantum.hpp>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "jit_build/build.hpp"
#include "llrt.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/program/program_impl.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/kernels/kernel.hpp"
#include "tt_memory.h"
#include "tt_metal/jit_build/build_env_manager.hpp"
#include <tt-umd/types/arch.hpp>

using std::vector;
using namespace tt;
using namespace tt::tt_metal;

namespace test_compile_sets_kernel_binaries_ns {

// The KernelSpec names of the program's kernels.
const std::vector<std::string> kKernelSpecNames = {"reader", "writer", "compute"};

std::string get_latest_kernel_binary_path(const std::string& kernel_root_path, const std::shared_ptr<Kernel>& kernel) {
    TT_FATAL(kernel != nullptr, "Error");
    TT_FATAL(std::filesystem::exists(kernel_root_path + kernel->name()), "Error");

    std::filesystem::path kernel_path{kernel_root_path + kernel->name()};
    std::filesystem::file_time_type ftime = std::filesystem::last_write_time(*kernel_path.begin());
    std::string latest_hash;
    for (const auto& dir_entry : std::filesystem::directory_iterator{kernel_path}) {
        auto kbtime = std::filesystem::last_write_time(dir_entry.path());
        if (kbtime > ftime) {
            ftime = kbtime;
            latest_hash = dir_entry.path().filename().string();
        }
    }
    TT_FATAL(not latest_hash.empty(), "Error");
    return kernel->name() + "/" + latest_hash;
}

// A Metal 2.0 reader -> compute -> writer program on `core`. The test only compiles it.
Program construct_program(distributed::MeshDevice& mesh_device, const CoreCoord& core) {
    const DFBSpecName INPUT_DFB{"input"};
    const DFBSpecName OUTPUT_DFB{"output"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    uint32_t single_tile_size = 2 * 1024;
    uint32_t num_tiles = 2048;

    uint32_t num_input_tiles = 8;
    DataflowBufferSpec input_dfb_spec{
        .unique_id = INPUT_DFB,
        .entry_size = single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    uint32_t num_output_tiles = 1;
    DataflowBufferSpec output_dfb_spec{
        .unique_id = OUTPUT_DFB,
        .entry_size = single_tile_size,
        .num_entries = num_output_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    // The processor and NOC of a data-movement kernel are Wormhole/Blackhole settings; Quasar ignores them and
    // assigns each kernel a data-movement processor of its own.
    auto dm_config = [](DataMovementProcessor processor, NOC noc) {
        return DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = processor,
                    .noc = noc,
                },
        };
    };

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary_push_n_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(INPUT_DFB, "out")},
        .runtime_arg_schema =
            {.runtime_arg_names = {"src_addr", "src_dram_bank_id", "num_tiles", "ublock_size_tiles", "reader_only"}},
        .hw_config = dm_config(DataMovementProcessor::RISCV_1, NOC::RISCV_1_default),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "dst_bank_id", "num_tiles", "dram_page_stride"}},
        .hw_config = dm_config(DataMovementProcessor::RISCV_0, NOC::RISCV_0_default),
    };

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_2_0.cpp",
        .dfb_bindings = {ConsumerOf(INPUT_DFB, "in"), ProducerOf(OUTPUT_DFB, "out")},
        .compile_time_args = {{"per_core_tile_cnt", num_tiles}},
        .hw_config = ComputeHardwareConfig{},
    };

    ProgramSpec spec{
        .name = "compile_sets_kernel_binaries",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {input_dfb_spec, output_dfb_spec},
        .work_units = {WorkUnitSpec{
            .name = "main",
            .kernels = {READER, WRITER, COMPUTE},
            .target_nodes = core,
        }},
    };
    return Program(mesh_device, spec);
}

// Multi-device compile test: one unit mesh per chip.
class CompileSetsKernelBinariesFixture : public AnyDispatchMeshDeviceFixture {};

// Compiling a program sets the binaries of each of its kernels, compiling an identical program again (after the
// kernel cache was cleared, and from several threads) gives the same binaries, and they match the ELFs on disk.
TEST_F(CompileSetsKernelBinariesFixture, CompileSetsKernelBinaries) {
    CoreCoord core = {0, 0};
    std::vector<Program> programs;
    // build key -> KernelSpec name -> the binaries of that kernel (one per processor it is built for)
    std::map<uint64_t, std::map<std::string, std::vector<const ll_api::memory*>>> kernel_binaries;
    const auto num_devices = devices_.size();
    const uint32_t programmable_core_index =
        MetalContext::instance().hal().get_programmable_core_type_index(HalProgrammableCoreType::TENSIX);

    for (size_t i = 0; i < num_devices; i++) {
        auto* device = devices_[i].get();

        programs.push_back(construct_program(*device, core));
        Program& program = programs.back();

        const KernelGroup* kernel_group = program.impl().kernels_on_core(core, programmable_core_index);
        TT_FATAL(kernel_group != nullptr, "Error");
        TT_FATAL(program.impl().num_kernels() == kKernelSpecNames.size(), "Error");

        auto mask =
            device->impl().metal_context().build_env_manager().get_device_build_env(device->build_id()).build_key();
        program.impl().compile(device);
        for (const auto& spec_name : kKernelSpecNames) {
            auto kernel = program.impl().get_kernel_by_spec_name(spec_name);
            TT_FATAL(kernel != nullptr, "Error");
            const auto& binaries = kernel->binaries(mask);
            TT_FATAL(
                binaries.size() == kernel->expected_num_binaries(),
                "Expected {} binaries for kernel {}, got {}",
                kernel->expected_num_binaries(),
                spec_name,
                binaries.size());
            if (device->arch() != tt::ARCH::QUASAR) {
                // Wormhole/Blackhole: one binary per data-movement kernel (the reader on NCRISC, the writer on BRISC)
                // and one per TRISC for the compute kernel.
                if (kernel->get_kernel_processor_class() == HalProcessorClassType::COMPUTE) {
                    TT_FATAL(binaries.size() == 3, "Expected 3 Compute binaries!");
                } else {
                    TT_FATAL(binaries.size() == 1, "Expected 1 data-movement binary for kernel {}!", spec_name);
                    TT_FATAL(
                        kernel->get_kernel_processor_type(0) == (spec_name == "reader" ? 1u : 0u),
                        "Kernel {} is on the wrong data-movement processor",
                        spec_name);
                }
            }
            kernel_binaries[mask][spec_name] = binaries;
        }
    }

    int num_compiles = 3;
    for (int iter = 0; iter < 3; iter++) {
        for (size_t i = 0; i < num_devices; i++) {
            auto& build_env_manager = devices_[i]->impl().metal_context().build_env_manager();
            for (const auto& spec_name : kKernelSpecNames) {
                std::filesystem::remove_all(
                    build_env_manager.get_device_build_env(devices_[i]->build_id())
                        .build_env.get_out_kernel_root_path() +
                    programs[i].impl().get_kernel_by_spec_name(spec_name)->name());
            }
        }
        jit_build_cache_clear();
        std::vector<std::thread> ths;
        ths.reserve(num_devices);
        for (size_t i = 0; i < num_devices; i++) {
            ths.emplace_back([&, i] {
                auto* device = devices_[i].get();
                // Constructed in the worker: Program(mesh_device, spec) compiles its kernels, so building it here keeps
                // the cold builds of the different devices concurrent.
                Program program = construct_program(*device, core);
                auto& build_env_manager = device->impl().metal_context().build_env_manager();
                const auto& hal = MetalContext::instance().hal();
                for (int j = 0; j < num_compiles; j++) {
                    auto mask = build_env_manager.get_device_build_env(device->build_id()).build_key();
                    program.impl().compile(device);
                    for (const auto& spec_name : kKernelSpecNames) {
                        auto kernel = program.impl().get_kernel_by_spec_name(spec_name);
                        TT_FATAL(kernel != nullptr, "Error");
                        const auto& golden_binaries = kernel_binaries.at(mask).at(spec_name);
                        TT_FATAL(kernel->binaries(mask) == golden_binaries, "Error");

                        const uint32_t processor_class_idx =
                            enchantum::to_underlying(kernel->get_kernel_processor_class());
                        const std::string kernel_name = get_latest_kernel_binary_path(
                            build_env_manager.get_device_build_env(device->build_id())
                                .build_env.get_out_kernel_root_path(),
                            kernel);
                        // One binary per processor the kernel is built for: BRISC or NCRISC, or TRISC0-2, on
                        // Wormhole/Blackhole.
                        for (int binary_idx = 0; binary_idx < kernel->expected_num_binaries(); binary_idx++) {
                            const uint32_t processor_type = kernel->get_kernel_processor_type(binary_idx);
                            std::string elf_path = build_env_manager
                                                       .get_kernel_build_state(
                                                           device->build_id(),
                                                           programmable_core_index,
                                                           processor_class_idx,
                                                           processor_type)
                                                       .get_target_out_path(kernel_name);
                            // E.g. CONTIGUOUS for NCRISC on Wormhole, CONTIGUOUS_XIP for the other processors.
                            const auto load_type =
                                hal.get_jit_build_config(programmable_core_index, processor_class_idx, processor_type)
                                    .memory_load;
                            const ll_api::memory& binary = llrt::get_risc_binary(elf_path, load_type);
                            TT_FATAL(
                                binary == *golden_binaries.at(binary_idx),
                                "Expected saved binary {} of kernel {} to be the same as binary in persistent cache",
                                binary_idx,
                                spec_name);
                        }
                    }
                }
            });
        }
        for (auto& th : ths) {
            th.join();
        }
    }
}

}  // namespace test_compile_sets_kernel_binaries_ns
