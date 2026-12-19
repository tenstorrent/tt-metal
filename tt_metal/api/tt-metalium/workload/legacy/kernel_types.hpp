// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <optional>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string_view>
#include <tt-umd/types/arch.hpp>
#include <unordered_map>
#include <string>
#include <vector>

#include <tt-metalium/workload/specification/compute_modes.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/specification/kernel_hardware_types.hpp>  // IWYU pragma: export

namespace tt::tt_metal {

// Conservative minimum number of runtime args (unique + common combined) guaranteed to be settable on
// any core type. This is a stable floor for callers that want a portable limit; it is NOT the enforced
// hard cap. The actual per-core ceiling is larger and computed by the runtime from the available L1
// kernel-config space for the target core type (see Kernel::validate_runtime_args_size).
constexpr uint32_t max_runtime_args = 341;

using KernelHandle = std::uint32_t;

struct DataMovementConfig {
    DataMovementProcessor processor = DataMovementProcessor::RISCV_0;  // For data transfer kernels: NCRISC & BRISC
    NOC noc = NOC::RISCV_0_default;
    NOC_MODE noc_mode = NOC_MODE::DM_DEDICATED_NOC;
    std::vector<uint32_t> compile_args;
    // Will cause CompileProgram to emit a file hlk_defines_generated.h
    // Each unique combination of defines will produce a unique compiled instantiation
    // This file is then automatically included in the generated compiled kernel files
    std::map<std::string, std::string> defines;
    // Both compile_args and named_compile_args contain compile time arguments
    // The former is accessed by index, the latter by name
    // Can be used in new/existing kernels by explicitly defining them in the config
    // Ex. std::vector<uint32_t> compile_args = {5, 7};
    //     std::unordered_map<std::string, uint32_t> named_compile_args = {{"arg1", 5}, {"arg2", 7}};
    //     CreateKernel(program, "kernel.cpp", core, DataMovementConfig{.compile_args = compile_args,
    //     .named_compile_args = named_compile_args})
    std::unordered_map<std::string, uint32_t> named_compile_args;
    // Set the compiler and linker optimization level
    KernelBuildOptLevel opt_level = KernelBuildOptLevel::O2;
    // Provide include paths for the kernel compiler (-I)
    std::vector<std::filesystem::path> compiler_include_paths;
    // Opt-in: omit chlkc_descriptors.h and exclude hlk_desc from KernelCompileHash so a single DM
    // ELF can be shared across CB/DFB data formats. Kernels setting this must use runtime page/entry
    // sizes (e.g., DataflowBuffer::get_entry_size() or runtime args) rather than get_tile_size() /
    // get_dataformat(), which will fail to compile when chlkc_descriptors.h is omitted.
    bool dtype_invariant = false;
};

struct ReaderDataMovementConfig : public DataMovementConfig {
    ReaderDataMovementConfig(
        std::vector<uint32_t> compile_args = {},
        std::map<std::string, std::string> defines = {},
        std::unordered_map<std::string, uint32_t> named_compile_args = {},
        KernelBuildOptLevel opt_level = KernelBuildOptLevel::O2,
        std::vector<std::filesystem::path> compiler_include_paths = {});
};

struct WriterDataMovementConfig : public DataMovementConfig {
    WriterDataMovementConfig(
        std::vector<uint32_t> compile_args = {},
        std::map<std::string, std::string> defines = {},
        std::unordered_map<std::string, uint32_t> named_compile_args = {},
        KernelBuildOptLevel opt_level = KernelBuildOptLevel::O2,
        std::vector<std::filesystem::path> compiler_include_paths = {});
};

struct ComputeConfig {
    MathFidelity math_fidelity = MathFidelity::HiFi4;
    bool fp32_dest_acc_en = false;
    bool dst_full_sync_en = false;
    std::vector<UnpackToDestMode> unpack_to_dest_mode;
    bool bfp8_pack_precise = false;
    bool math_approx_mode = false;
    // Opt-in: compile this kernel's TRISC2 (pack) binary with the RISC-V Vector (Zve32f)
    // extension enabled. Blackhole only (program compile fails on other archs). The unpack and
    // math TRISC compiles are unchanged, and the vector unit is reachable only through explicit
    // intrinsics (auto-vectorization stays disabled); guard kernel-side vector code with
    // the compiler-provided __riscv_vector macro or the pack-thread defines.
    bool enable_trisc2_rvv = false;
    std::vector<uint32_t> compile_args;
    // Will cause CompileProgram to emit a file hlk_defines_generated.h
    // Each unique combination of defines will produce a unique compiled instantiation
    // This file is then automatically included in the generated compiled kernel files
    std::map<std::string, std::string> defines;
    // Both compile_args and named_compile_args contain compile time arguments
    // The former is accessed by index, the latter by name
    // Can be used in new/existing kernels by explicitly defining them in the config
    // Ex. std::vector<uint32_t> compile_args = {5, 7};
    //     std::unordered_map<std::string, uint32_t> named_compile_args = {{"arg1", 5}, {"arg2", 7}};
    //     CreateKernel(program, "kernel.cpp", core, ComputeConfig{.compile_args = compile_args, .named_compile_args =
    //     named_compile_args})
    std::unordered_map<std::string, uint32_t> named_compile_args;
    // Set the compiler and linker optimization level
    KernelBuildOptLevel opt_level = KernelBuildOptLevel::O3;
    // Provide include paths for the kernel compiler (-I)
    std::vector<std::filesystem::path> compiler_include_paths;
};

// These are only used in op_profiler, are unstable and have not been designed for general use.
namespace detail {

inline NOC preferred_noc_for_dram_read(ARCH arch) {
    switch (arch) {
        case ARCH::WORMHOLE_B0:
        default: return NOC::NOC_0;
    }
}

inline NOC preferred_noc_for_dram_write(ARCH arch) {
    switch (arch) {
        case ARCH::WORMHOLE_B0:
        default: return NOC::NOC_1;
    }
}

struct KernelBinaryMeta {
    // This maps to Kernel::get_kernel_processor_type
    using ProcessorType = uint32_t;
    ProcessorType processor_type;
    std::size_t packed_size;
};

struct KernelMeta {
    // Kernel identifiers:
    // Owner for name and source is the Program class,
    // (direct owner is the Kernel class internally)
    std::string_view name, source;

    // Core identifiers:
    HalProcessorClassType processor_class;
    HalProgrammableCoreType programmable_core_type;

    // Core configuration:
    // This optinonal only contains a MathFidelity if the kernel is a compute kernel
    std::optional<MathFidelity> math_fidelity;

    // Binary metadata:
    std::vector<KernelBinaryMeta> binary_meta;
};

}  // namespace detail

}  // namespace tt::tt_metal
