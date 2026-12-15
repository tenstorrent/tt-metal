// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common/device_fixture.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>

#include <tt-metalium/vocabulary/hal_types.hpp>
#include "jit_build/build.hpp"
#include "tt_metal/jit_build/build_env_manager.hpp"
#include <tt-umd/types/arch.hpp>

// Access to internal API: ProgramImpl::num_kernel, get_kernel, MeshDeviceImpl
#include "impl/program/program_impl.hpp"
#include "impl/kernels/kernel.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_context.hpp"

using std::vector;
using namespace tt;
using namespace tt::tt_metal;

namespace test_compile_program_ns {

struct KernelCacheStatus {
    std::unordered_map<std::string, std::string> kernel_name_to_hash_str;
    std::unordered_map<std::string, bool> kernel_name_to_cache_hit;
};

void ClearKernelCache(const std::string& kernel_root_path) {
    std::filesystem::remove_all(kernel_root_path);
    jit_build_cache_clear();
}

std::string get_kernel_root_path(distributed::MeshDevice& device) {
    return device.impl()
        .metal_context()
        .build_env_manager()
        .get_device_build_env(device.build_id())
        .build_env.get_out_kernel_root_path();
}

// This assumes binaries are written to specific location: kernel_compile_outpath / kernel_name / hash
std::unordered_map<std::string, std::string> get_last_program_binary_path(
    const Program& program, const std::string& kernel_root_path) {
    std::unordered_map<std::string, std::string> kernel_name_to_last_compiled_dir;
    for (size_t kernel_id = 0; kernel_id < program.impl().num_kernels(); kernel_id++) {
        auto kernel = program.impl().get_kernel(kernel_id);
        if (not std::filesystem::exists(kernel_root_path + kernel->name())) {
            continue;
        }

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
        kernel_name_to_last_compiled_dir.insert({kernel->name(), latest_hash});
    }
    return kernel_name_to_last_compiled_dir;
}

// As above, for every kernel directory under kernel_root_path (whichever program the kernels belong to).
std::unordered_map<std::string, std::string> get_last_binary_path_of_all_kernels(const std::string& kernel_root_path) {
    std::unordered_map<std::string, std::string> kernel_name_to_last_compiled_dir;
    if (not std::filesystem::exists(kernel_root_path)) {
        return kernel_name_to_last_compiled_dir;
    }
    for (const auto& kernel_dir : std::filesystem::directory_iterator{kernel_root_path}) {
        if (not kernel_dir.is_directory()) {
            continue;
        }
        const std::filesystem::path& kernel_path = kernel_dir.path();
        std::filesystem::file_time_type ftime = std::filesystem::last_write_time(*kernel_path.begin());
        std::string latest_hash;
        for (const auto& dir_entry : std::filesystem::directory_iterator{kernel_path}) {
            auto kbtime = std::filesystem::last_write_time(dir_entry.path());
            if (kbtime > ftime) {
                ftime = kbtime;
                latest_hash = dir_entry.path().filename().string();
            }
        }
        if (not latest_hash.empty()) {
            kernel_name_to_last_compiled_dir.insert({kernel_path.filename().string(), latest_hash});
        }
    }
    return kernel_name_to_last_compiled_dir;
}

// The cache status of each kernel of `program`, from the last compiled binary directory of each kernel before and
// after the program was compiled.
KernelCacheStatus make_kernel_cache_status(
    const std::unordered_map<std::string, std::string>& pre_compile_kernel_to_hash_str,
    const std::unordered_map<std::string, std::string>& post_compile_kernel_to_hash_str) {
    KernelCacheStatus kernel_cache_status;
    for (const auto& [kernel_name, hash_str] : post_compile_kernel_to_hash_str) {
        if (!pre_compile_kernel_to_hash_str.contains(kernel_name)) {
            kernel_cache_status.kernel_name_to_cache_hit.insert({kernel_name, false});
        } else {
            const auto& prev_hash_str = pre_compile_kernel_to_hash_str.at(kernel_name);
            bool cache_hit = hash_str == prev_hash_str;
            kernel_cache_status.kernel_name_to_cache_hit.insert({kernel_name, cache_hit});
        }
        kernel_cache_status.kernel_name_to_hash_str.insert({kernel_name, hash_str});
    }
    return kernel_cache_status;
}

// Compiles a program that already exists (again).
KernelCacheStatus CompileProgramTestWrapper(
    distributed::MeshDevice& device, Program& program, bool /*profile_kernel*/ = false) {
    std::unordered_map<std::string, std::string> pre_compile_kernel_to_hash_str =
        get_last_program_binary_path(program, get_kernel_root_path(device));

    program.impl().compile(&device);

    std::unordered_map<std::string, std::string> post_compile_kernel_to_hash_str =
        get_last_program_binary_path(program, get_kernel_root_path(device));

    return make_kernel_cache_status(pre_compile_kernel_to_hash_str, post_compile_kernel_to_hash_str);
}

struct ProgramAttributes {
    uint32_t num_tiles = 2048;
    MathFidelity math_fidelity = MathFidelity::HiFi4;
    bool fp32_dest_acc_en = false;
    bool math_approx_mode = false;
    DataMovementProcessor reader_processor = DataMovementProcessor::RISCV_1;
    DataMovementProcessor writer_processor = DataMovementProcessor::RISCV_0;
    NOC reader_noc = NOC::RISCV_1_default;
    NOC writer_noc = NOC::RISCV_0_default;
    tt::DataFormat data_format = tt::DataFormat::Float16_b;
    // Declare the output DFB before the input DFB in the ProgramSpec. The framework numbers DFBs in declaration
    // order, so this changes the DFB ids the kernels are compiled with.
    bool output_dfb_first = false;
};

// A Metal 2.0 reader -> compute -> writer program on core (0, 0). The tests only compile it.
// Constructing a Program from a ProgramSpec compiles the kernels of the program it makes (it calls
// ProgramImpl::compile_and_allocate), so a test that checks whether that compile hit the kernel cache must use
// create_and_compile_program below.
Program create_program(distributed::MeshDevice& mesh_device, const ProgramAttributes& program_attributes) {
    const NodeCoord core{0, 0};
    const DFBSpecName INPUT_DFB{"input"};
    const DFBSpecName OUTPUT_DFB{"output"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    // The entry size stays the same whatever the data format, so that changing the format changes nothing else.
    uint32_t single_tile_size = 2 * 1024;

    uint32_t num_input_tiles = 8;
    DataflowBufferSpec input_dfb_spec{
        .unique_id = INPUT_DFB,
        .entry_size = single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = program_attributes.data_format,
    };

    uint32_t num_output_tiles = 1;
    DataflowBufferSpec output_dfb_spec{
        .unique_id = OUTPUT_DFB,
        .entry_size = single_tile_size,
        .num_entries = num_output_tiles,
        .data_format_metadata = program_attributes.data_format,
    };

    // The processor and NOC of a data-movement kernel are Wormhole/Blackhole settings; Quasar ignores them.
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
        .hw_config = dm_config(program_attributes.reader_processor, program_attributes.reader_noc),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "dst_bank_id", "num_tiles", "dram_page_stride"}},
        .hw_config = dm_config(program_attributes.writer_processor, program_attributes.writer_noc),
    };

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_2_0.cpp",
        .dfb_bindings = {ConsumerOf(INPUT_DFB, "in"), ProducerOf(OUTPUT_DFB, "out")},
        .compile_time_args = {{"per_core_tile_cnt", program_attributes.num_tiles}},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = program_attributes.math_fidelity,
                .sfpu_precision_mode =
                    program_attributes.math_approx_mode ? Precision::Approximate : Precision::Precise,
                .enable_32_bit_dest = program_attributes.fp32_dest_acc_en,
                // The default mode, stated explicitly: a ProgramSpec must do so for a Float32 DFB that is consumed
                // with a 32-bit dest (the data format step of CompileProgramWithModifiedProgram on Quasar).
                .unpack_modes = {{INPUT_DFB, UnpackMode::UnpackToSrc}},
            },
    };

    ProgramSpec spec{
        .name = "compile_program",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = program_attributes.output_dfb_first ? std::vector{output_dfb_spec, input_dfb_spec}
                                                                : std::vector{input_dfb_spec, output_dfb_spec},
        .work_units = {WorkUnitSpec{
            .name = "main",
            .kernels = {READER, WRITER, COMPUTE},
            .target_nodes = core,
        }},
    };
    return Program(mesh_device, spec);
}

struct CompiledProgram {
    Program program;
    KernelCacheStatus kernel_cache_status;
};

// Makes the program, which compiles its kernels, and reports whether each kernel hit the kernel cache.
CompiledProgram create_and_compile_program(
    distributed::MeshDevice& device, const ProgramAttributes& program_attributes) {
    const std::string kernel_root_path = get_kernel_root_path(device);
    const auto pre_compile_kernel_to_hash_str = get_last_binary_path_of_all_kernels(kernel_root_path);

    Program program = create_program(device, program_attributes);
    // Already done by the Program constructor, except on a mock device.
    program.impl().compile(&device);

    const auto post_compile_kernel_to_hash_str = get_last_program_binary_path(program, kernel_root_path);
    return CompiledProgram{
        .program = std::move(program),
        .kernel_cache_status =
            make_kernel_cache_status(pre_compile_kernel_to_hash_str, post_compile_kernel_to_hash_str),
    };
}

void assert_kernel_binary_path_exists(
    const Program& program, const std::string& kernel_root_path, const KernelCacheStatus& kernel_cache_status) {
    auto kernel_name_to_hash = kernel_cache_status.kernel_name_to_hash_str;
    for (size_t kernel_id = 0; kernel_id < program.impl().num_kernels(); kernel_id++) {
        auto kernel = program.impl().get_kernel(kernel_id);
        auto hash = kernel_name_to_hash.at(kernel->name());
        auto kernel_binary_path = kernel_root_path + kernel->name() + "/" + hash;
        TT_FATAL(std::filesystem::exists(kernel_binary_path), "Expected {} folder to exist!", kernel_binary_path);
    }
}

void assert_program_cache_hit_status(
    const Program& program, bool hit_expected, const KernelCacheStatus& kernel_cache_status) {
    auto kernel_name_to_cache_hit_status = kernel_cache_status.kernel_name_to_cache_hit;
    for (size_t kernel_id = 0; kernel_id < program.impl().num_kernels(); kernel_id++) {
        auto kernel = program.impl().get_kernel(kernel_id);
        auto hit_status = kernel_name_to_cache_hit_status.at(kernel->name());
        TT_FATAL(
            hit_status == hit_expected,
            "Did not get expected cache status {} for kernel {}",
            hit_expected,
            kernel->name());
    }
}

void assert_kernel_hash_matches(
    const std::unordered_map<std::string, std::string>& golden_kernel_name_to_hash,
    const KernelCacheStatus& kernel_cache_status) {
    for (const auto& [kernel_name, hash] : kernel_cache_status.kernel_name_to_hash_str) {
        const auto& expected_hash = golden_kernel_name_to_hash.at(kernel_name);
        TT_FATAL(hash == expected_hash, "Expected hash for {} {} but got {}", kernel_name, expected_hash, hash);
    }
}

void assert_hash_comparison_for_kernel_type(
    const Program& program,
    const std::unordered_map<std::string, std::string>& prev_kernel_name_to_hash,
    const std::unordered_map<HalProcessorClassType, bool>& type_to_same_hash_expected,
    const KernelCacheStatus& kernel_cache_status) {
    auto curr_kernel_name_to_hash = kernel_cache_status.kernel_name_to_hash_str;
    for (size_t kernel_id = 0; kernel_id < program.impl().num_kernels(); kernel_id++) {
        auto kernel = program.impl().get_kernel(kernel_id);
        auto prev_hash = prev_kernel_name_to_hash.at(kernel->name());
        auto curr_hash = curr_kernel_name_to_hash.at(kernel->name());
        bool same_hash_expected = type_to_same_hash_expected.at(kernel->get_kernel_processor_class());
        if (same_hash_expected) {
            TT_FATAL(prev_hash == curr_hash, "Expected same hashes for {}", kernel->name());
        } else {
            TT_FATAL(prev_hash != curr_hash, "Expected different hashes for {}", kernel->name());
        }
    }
}

void assert_cache_hit_status_for_kernel_type(
    const Program& program,
    const std::unordered_map<HalProcessorClassType, bool>& type_to_cache_hit_status,
    const KernelCacheStatus& kernel_cache_status) {
    auto kernel_name_to_cache_hit_status = kernel_cache_status.kernel_name_to_cache_hit;
    for (size_t kernel_id = 0; kernel_id < program.impl().num_kernels(); kernel_id++) {
        auto kernel = program.impl().get_kernel(kernel_id);
        bool hit_expected = type_to_cache_hit_status.at(kernel->get_kernel_processor_class());
        auto hit_status = kernel_name_to_cache_hit_status.at(kernel->name());
        TT_FATAL(
            hit_status == hit_expected,
            "Did not get expected cache status {} for kernel {}",
            hit_expected,
            kernel->name());
    }
}

std::unordered_map<std::string, std::string> compile_program_with_modified_kernel(
    distributed::MeshDevice& device,
    const ProgramAttributes& attributes,
    const std::unordered_map<std::string, std::string>& prev_kernel_name_to_hash,
    const std::unordered_map<HalProcessorClassType, bool>& kernel_type_to_cache_hit_status) {
    auto [program, kernel_cache_status] = create_and_compile_program(device, attributes);
    assert_kernel_binary_path_exists(program, get_kernel_root_path(device), kernel_cache_status);
    assert_cache_hit_status_for_kernel_type(program, kernel_type_to_cache_hit_status, kernel_cache_status);
    assert_hash_comparison_for_kernel_type(
        program, prev_kernel_name_to_hash, kernel_type_to_cache_hit_status, kernel_cache_status);
    std::unordered_map<std::string, std::string> kernel_name_to_hash = kernel_cache_status.kernel_name_to_hash_str;
    return kernel_name_to_hash;
}

TEST_F(UnitMeshAnyDispatchFixture, CompileProgramInLoop) {
    ClearKernelCache(get_kernel_root_path(this->device()));
    ProgramAttributes default_attributes;

    // The first compile is the one that making the program does.
    auto [program, first_kernel_cache_status] = create_and_compile_program(this->device(), default_attributes);
    assert_kernel_binary_path_exists(program, get_kernel_root_path(this->device()), first_kernel_cache_status);
    assert_program_cache_hit_status(program, /*hit_expected=*/false, first_kernel_cache_status);
    const std::unordered_map<std::string, std::string> kernel_name_to_hash =
        first_kernel_cache_status.kernel_name_to_hash_str;

    static constexpr int num_compiles = 10;
    for (int compile_idx = 1; compile_idx < num_compiles; compile_idx++) {
        auto kernel_cache_status = CompileProgramTestWrapper(this->device(), program);
        assert_program_cache_hit_status(program, /*hit_expected=*/true, kernel_cache_status);
        assert_kernel_hash_matches(kernel_name_to_hash, kernel_cache_status);
    }
}

TEST_F(UnitMeshAnyDispatchFixture, CompileProgramAfterCleanKernelBinaryDirectory) {
    ClearKernelCache(get_kernel_root_path(this->device()));

    ProgramAttributes default_attributes;
    auto [program, kernel_cache_status] = create_and_compile_program(this->device(), default_attributes);

    assert_kernel_binary_path_exists(program, get_kernel_root_path(this->device()), kernel_cache_status);
    assert_program_cache_hit_status(program, /*hit_expected=*/false, kernel_cache_status);
    std::unordered_map<std::string, std::string> kernel_name_to_hash = kernel_cache_status.kernel_name_to_hash_str;

    ClearKernelCache(get_kernel_root_path(this->device()));
    auto [second_program, second_kernel_cache_status] = create_and_compile_program(this->device(), default_attributes);
    assert_program_cache_hit_status(second_program, /*hit_expected=*/false, second_kernel_cache_status);
    assert_kernel_hash_matches(kernel_name_to_hash, second_kernel_cache_status);
}

TEST_F(UnitMeshAnyDispatchFixture, CompileProgramWithModifiedProgram) {
    const static std::unordered_map<HalProcessorClassType, bool> compute_miss_data_movement_hit = {
        {HalProcessorClassType::COMPUTE, false}, {HalProcessorClassType::DM, true}};

    const static std::unordered_map<HalProcessorClassType, bool> compute_hit_data_movement_miss = {
        {HalProcessorClassType::COMPUTE, true}, {HalProcessorClassType::DM, false}};

    const static std::unordered_map<HalProcessorClassType, bool> compute_hit_data_movement_hit = {
        {HalProcessorClassType::COMPUTE, true}, {HalProcessorClassType::DM, true}};

    const static std::unordered_map<HalProcessorClassType, bool> compute_miss_data_movement_miss = {
        {HalProcessorClassType::COMPUTE, false}, {HalProcessorClassType::DM, false}};

    ClearKernelCache(get_kernel_root_path(this->device()));

    ProgramAttributes attributes;
    auto [program, kernel_cache_status] = create_and_compile_program(this->device(), attributes);
    assert_kernel_binary_path_exists(program, get_kernel_root_path(this->device()), kernel_cache_status);
    assert_program_cache_hit_status(program, /*hit_expected=*/false, kernel_cache_status);
    std::unordered_map<std::string, std::string> kernel_name_to_hash = kernel_cache_status.kernel_name_to_hash_str;

    // Modify compute kernel compile time args - expect cache miss for compute kernel
    attributes.num_tiles = 1024;
    kernel_name_to_hash = compile_program_with_modified_kernel(
        this->device(), attributes, kernel_name_to_hash, compute_miss_data_movement_hit);

    // Modify compute kernel math fidelity - expect cache miss for compute kernel
    attributes.math_fidelity = MathFidelity::LoFi;
    kernel_name_to_hash = compile_program_with_modified_kernel(
        this->device(), attributes, kernel_name_to_hash, compute_miss_data_movement_hit);

    // Modify compute kernel fp32_dest_acc_en - expect cache miss for compute kernel
    attributes.fp32_dest_acc_en = true;
    kernel_name_to_hash = compile_program_with_modified_kernel(
        this->device(), attributes, kernel_name_to_hash, compute_miss_data_movement_hit);

    // Modify compute kernel math_approx_mode - expect cache miss for compute kernel
    attributes.math_approx_mode = true;
    kernel_name_to_hash = compile_program_with_modified_kernel(
        this->device(), attributes, kernel_name_to_hash, compute_miss_data_movement_hit);

    // Modify data movement kernel noc - expect cache miss for data movement kernels.
    // (Quasar has a single NOC and ignores this Wormhole/Blackhole setting, so there is nothing to modify.)
    const bool is_quasar = this->device().arch() == tt::ARCH::QUASAR;
    if (!is_quasar) {
        attributes.reader_noc = NOC::RISCV_0_default;
        attributes.writer_noc = NOC::RISCV_1_default;
        kernel_name_to_hash = compile_program_with_modified_kernel(
            this->device(), attributes, kernel_name_to_hash, compute_hit_data_movement_miss);
    }

    // Modify data movement kernel processor - expect cache hit
    attributes.reader_processor = DataMovementProcessor::RISCV_1;
    attributes.writer_processor = DataMovementProcessor::RISCV_0;
    kernel_name_to_hash = compile_program_with_modified_kernel(
        this->device(), attributes, kernel_name_to_hash, compute_hit_data_movement_hit);

    // Modify dataflow buffer data format - expect cache miss for all kernels.
    // (Quasar does not support Bfp8_b, so it switches to Float32 instead.)
    attributes.data_format = is_quasar ? tt::DataFormat::Float32 : tt::DataFormat::Bfp8_b;
    kernel_name_to_hash = compile_program_with_modified_kernel(
        this->device(), attributes, kernel_name_to_hash, compute_miss_data_movement_miss);

    // Modify dataflow buffer ids (a Metal 2.0 program does not choose buffer indices; the framework numbers the
    // DFBs in declaration order) - expect cache miss for all kernels
    attributes.output_dfb_first = true;
    kernel_name_to_hash = compile_program_with_modified_kernel(
        this->device(), attributes, kernel_name_to_hash, compute_miss_data_movement_miss);
}

}  // namespace test_compile_program_ns
