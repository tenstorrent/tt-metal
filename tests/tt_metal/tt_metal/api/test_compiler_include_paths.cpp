// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// KernelSpec::compiler_options.include_paths end to end through the JIT build (mock Blackhole, compile only):
// the paths reach gcc as -I, relative paths resolve against the CWD, unresolvable ones fail at Program
// construction, the path list keys the kernel hash, and header edits under an include path trigger a rebuild.

#include <gtest/gtest.h>
#include <enchantum/enchantum.hpp>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/workload/specification/program_spec.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build/build.hpp"
#include "jit_build/build_env_manager.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"
#include "distributed/mesh_device_impl.hpp"

namespace tt::tt_metal {

// Named namespace (not anonymous): gtest's generated test classes derive from the fixture with external linkage.
class CompilerIncludePathsTest : public test_helpers::MockMeshDeviceFixture<tt::ARCH::BLACKHOLE> {
protected:
    static constexpr const char* kKernelName = "dm_kernel";

    static KernelSpec MakeKernel(std::string source, std::vector<std::filesystem::path> include_paths) {
        KernelSpec kernel{
            .unique_id = KernelSpecName{kKernelName},
            .source = KernelSpec::SourceCode{std::move(source)},
            .hw_config = DataMovementHardwareConfig{
                .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0}},
        };
        kernel.compiler_options.include_paths = std::move(include_paths);
        return kernel;
    }

    Program MakeProgram(KernelSpec kernel) {
        ProgramSpec spec{
            .name = "compiler_include_paths",
            .kernels = {std::move(kernel)},
            .work_units = {WorkUnitSpec{
                .name = "main", .kernels = {KernelSpecName{kKernelName}}, .target_nodes = CoreCoord{0, 0}}},
        };
        return Program(*mesh_device_, spec);
    }

    // A fresh temp dir holding user_header.h, which defines USER_HEADER_SENTINEL.
    static std::filesystem::path StageIncludeDir(const std::string& tag) {
        const std::filesystem::path dir =
            std::filesystem::temp_directory_path() /
            ("tt_metal_compiler_include_paths_" + tag + "_" +
             std::to_string(::testing::UnitTest::GetInstance()->random_seed()));
        std::filesystem::create_directories(dir);
        WriteHeader(dir, 0xC0DE);
        return dir;
    }

    static void WriteHeader(const std::filesystem::path& dir, uint32_t sentinel) {
        std::ofstream header(dir / "user_header.h");
        header << "#pragma once\n#define USER_HEADER_SENTINEL 0x" << std::hex << sentinel << "u\n";
    }

    // Only compiles if user_header.h is found via -I. The volatile L1 store keeps the constant in the binary.
    static constexpr const char* kSentinelKernel = R"(
#include "user_header.h"

void kernel_main() {
    volatile uint32_t tt_l1_ptr* l1_ptr = (volatile uint32_t tt_l1_ptr*)0x100000;
    *l1_ptr = USER_HEADER_SENTINEL;
}
)";
};

TEST_F(CompilerIncludePathsTest, CompilerIncludePathsAreHonoredByJitBuild) {
    const auto include_dir = StageIncludeDir("honored");
    EXPECT_NO_THROW({
        Program program = MakeProgram(MakeKernel(kSentinelKernel, {include_dir}));
        program.impl().compile(&mesh_device_->impl());
    });
    std::filesystem::remove_all(include_dir);
}

// Relative paths are resolved against the current working directory.
TEST_F(CompilerIncludePathsTest, CompilerIncludePathsResolveRelativeViaCwd) {
    const auto absolute_include_dir = StageIncludeDir("relative");
    const auto relative_include_dir = std::filesystem::relative(absolute_include_dir, std::filesystem::current_path());
    ASSERT_TRUE(relative_include_dir.is_relative()) << "Test setup error: expected a relative path";
    EXPECT_NO_THROW({
        Program program = MakeProgram(MakeKernel(kSentinelKernel, {relative_include_dir}));
        program.impl().compile(&mesh_device_->impl());
    });
    std::filesystem::remove_all(absolute_include_dir);
}

// A relative path that doesn't resolve to an existing directory fails fast at kernel construction
// (rather than silently degrading at compile time).
TEST_F(CompilerIncludePathsTest, CompilerIncludePathsUnresolvedRelativePathThrows) {
    EXPECT_THROW(
        MakeProgram(MakeKernel("void kernel_main() {}", {"this_directory_does_not_exist_anywhere_xyz123"})),
        std::exception);
}

// Kernels differing only in include paths must not collide on the same kernel-binary cache slot: different
// -I lists can resolve different headers at the same #include line.
TEST_F(CompilerIncludePathsTest, CompilerIncludePathsAffectKernelHash) {
    // Absolute paths need not exist (the resolver passes them through unmodified).
    Program program_a = MakeProgram(MakeKernel("void kernel_main() {}", {"/tmp/compiler_include_paths_test_path_a"}));
    Program program_b = MakeProgram(MakeKernel("void kernel_main() {}", {"/tmp/compiler_include_paths_test_path_b"}));
    EXPECT_NE(
        program_a.impl().get_kernel_by_spec_name(kKernelName)->compute_hash(),
        program_b.impl().get_kernel_by_spec_name(kKernelName)->compute_hash())
        << "Kernels with different include paths must produce different compute_hash() values";
}

// Editing a header reachable via an include path must trigger a rebuild even though the kernel source and the
// path list are unchanged: compute_hash() depends on the path list only (same cache slot), and the .dephash
// mechanism (gcc -MF) must notice the header's content changed.
TEST_F(CompilerIncludePathsTest, HeaderEditTriggersRebuild) {
    const auto include_dir = StageIncludeDir("rebuild");
    auto read_file_bytes = [](const std::filesystem::path& p) {
        std::ifstream f(p, std::ios::binary);
        return std::vector<char>{std::istreambuf_iterator<char>(f), {}};
    };
    auto compile_and_get_elf_path = [&]() -> std::filesystem::path {
        Program program = MakeProgram(MakeKernel(kSentinelKernel, {include_dir}));
        program.impl().compile(&mesh_device_->impl());
        const auto kernel = program.impl().get_kernel_by_spec_name(kKernelName);
        auto& context = MetalContext::instance(kernel->get_context_id());
        const uint32_t core_idx =
            context.hal().get_programmable_core_type_index(kernel->get_kernel_programmable_core_type());
        const uint32_t class_idx = enchantum::to_underlying(kernel->get_kernel_processor_class());
        const JitBuildState& build_state = context.build_env_manager().get_kernel_build_state(
            mesh_device_->build_id(), core_idx, class_idx, kernel->get_kernel_processor_type(0));
        return build_state.get_target_out_path(kernel->get_full_kernel_name());
    };

    const auto elf_path_v1 = compile_and_get_elf_path();
    ASSERT_TRUE(std::filesystem::exists(elf_path_v1));
    const auto bytes_v1 = read_file_bytes(elf_path_v1);
    ASSERT_FALSE(bytes_v1.empty());

    WriteHeader(include_dir, 0xBEEF);
    // The in-process JitBuildCache is keyed on compute_hash and would skip the build entirely; clear it so the
    // disk-level dephash check is what decides. (Real header edits happen between processes.)
    jit_build_cache_clear();

    const auto elf_path_v2 = compile_and_get_elf_path();
    EXPECT_EQ(elf_path_v1, elf_path_v2) << "Same source + same include-path list should map to the same cache slot";
    EXPECT_NE(bytes_v1, read_file_bytes(elf_path_v2))
        << "Editing a header under an include path should trigger a rebuild (.dephash missed the edit)";
    std::filesystem::remove_all(include_dir);
}

}  // namespace tt::tt_metal
