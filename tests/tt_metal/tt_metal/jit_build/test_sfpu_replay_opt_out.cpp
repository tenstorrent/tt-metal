// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compile-only coverage for internal::DISABLE_SFPU_REPLAY_OPTIMIZATION_DEFINE — the kernel define that
// compiles a compute kernel's TRISC binaries with -mno-tt-tensix-optimize-replay
// (tenstorrent/tt-metal#58433).
//
//  - Define absent: no TRISC compile recipe carries the flag (default builds are unchanged).
//  - Define present: every TRISC recipe (unpack, math, pack) carries it, nothing else in their cflags
//    changes, and the kernel's JIT cache key changes. The kernel still compiles.
//
// Runs on a mock Blackhole and a mock Quasar; on Quasar only the define-absent case runs.

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "tt_metal/impl/kernels/kernel_build_options.hpp"
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build_device_fixture.hpp"

namespace tt::tt_metal {

namespace {

constexpr const char* kBlankComputeKernel = "tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp";
constexpr const char* kNoReplayFlag = "-mno-tt-tensix-optimize-replay";
constexpr const char* kNoReplayDefine = internal::DISABLE_SFPU_REPLAY_OPTIMIZATION_DEFINE;
constexpr const char* kQuasarNotImplemented = "SFPU replay opt-out is not implemented for Quasar";

// Removes every occurrence of the opt-out flag, so the rest of a recipe can be compared.
std::string without_flag(std::string cflags) {
    const std::string flag(kNoReplayFlag);
    for (auto pos = cflags.find(flag); pos != std::string::npos; pos = cflags.find(flag)) {
        cflags.erase(pos, flag.size());
    }
    std::string squeezed;
    for (char c : cflags) {
        if (!(c == ' ' && !squeezed.empty() && squeezed.back() == ' ')) {
            squeezed += c;
        }
    }
    return squeezed;
}

}  // namespace

// Fixture lives in the named namespace (see jit_build_device_fixture.hpp).
template <typename MockArch>
class SfpuReplayOptOutFixture : public JitBuildDeviceFixture<MockArch> {
protected:
    std::shared_ptr<Kernel> compile_blank(bool disable_sfpu_replay_optimization) {
        KernelSpec spec{
            .unique_id = KernelSpecName{"blank"},
            .source = std::filesystem::path(kBlankComputeKernel),
            .hw_config = ComputeHardwareConfig{},
        };
        if (disable_sfpu_replay_optimization) {
            spec.compiler_options.defines = {{kNoReplayDefine, "1"}};
        }
        return this->compile_single_kernel_spec(std::move(spec));
    }
};

TYPED_TEST_SUITE(SfpuReplayOptOutFixture, JitBuildMockArchs, JitBuildMockArchName);

TYPED_TEST(SfpuReplayOptOutFixture, DefineAbsentRecipesOmitTheFlag) {
    auto kernel = this->compile_blank(/*disable_sfpu_replay_optimization=*/false);
    for (uint32_t processor_id : this->binary_processor_types(*kernel)) {
        EXPECT_EQ(this->recipe_cflags(kernel, processor_id).find(kNoReplayFlag), std::string::npos)
            << "trisc" << processor_id;
    }
}

TYPED_TEST(SfpuReplayOptOutFixture, DefineFlagReachesEveryTriscRecipe) {
    JIT_BUILD_SKIP_ON_QUASAR(kQuasarNotImplemented);
    auto kernel_off = this->compile_blank(/*disable_sfpu_replay_optimization=*/false);
    auto kernel_on = this->compile_blank(/*disable_sfpu_replay_optimization=*/true);

    // Opting out must re-key the JIT cache.
    EXPECT_NE(kernel_on->get_full_kernel_name(), kernel_off->get_full_kernel_name());

    for (uint32_t processor_id : this->binary_processor_types(*kernel_on)) {
        const std::string on = this->recipe_cflags(kernel_on, processor_id);
        EXPECT_NE(on.find(kNoReplayFlag), std::string::npos) << "trisc" << processor_id;
        // Nothing else in the recipe changes.
        EXPECT_EQ(without_flag(on), without_flag(this->recipe_cflags(kernel_off, processor_id)))
            << "trisc" << processor_id;
    }
}

}  // namespace tt::tt_metal
