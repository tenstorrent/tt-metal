// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <enchantum/enchantum.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "common/mesh_dispatch_fixture.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/metal2_host_api/program_spec/program_spec_internal.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build/build_env_manager.hpp"

namespace tt::tt_metal {

struct MockBlackhole {
    static constexpr tt::ARCH arch = tt::ARCH::BLACKHOLE;
    static constexpr const char* name = "Blackhole";
};
struct MockQuasar {
    static constexpr tt::ARCH arch = tt::ARCH::QUASAR;
    static constexpr const char* name = "Quasar";
};
using JitBuildMockArchs = ::testing::Types<MockBlackhole, MockQuasar>;
struct JitBuildMockArchName {
    template <typename MockArch>
    static std::string GetName(int) {
        return MockArch::name;
    }
};

// JIT-build fixture on a mock device of MockArch, so every compile is pure host-side JIT and no
// silicon or simulator is touched on any runner. Kernels are compiled, never dispatched. Test files
// instantiate it for every arch with TYPED_TEST_SUITE(..., JitBuildMockArchs, JitBuildMockArchName).
//
// Lives in the named namespace, as do the arch tags: gtest's generated test classes derive from it
// with external linkage, and an anonymous-namespace base trips -Werror=subobject-linkage under gcc
// Unity builds (merge-queue build-sweeps).
template <typename MockArch>
class JitBuildDeviceFixture : public MeshDispatchFixture {
protected:
    // Device setup happens at suite scope (MeshDispatchFixture::SetUpTestSuite), so the mock must be
    // registered there, before the base fixture opens its shared devices.
    static void SetUpTestSuite() {
        experimental::configure_mock_mode(MockArch::arch, 1);
        MeshDispatchFixture::SetUpTestSuite();
    }
    static void TearDownTestSuite() {
        MeshDispatchFixture::TearDownTestSuite();
        experimental::disable_mock_mode();
    }

    void SetUp() override {
        MeshDispatchFixture::SetUp();
        ASSERT_EQ(devices_.at(0)->arch(), MockArch::arch);
    }

    static constexpr bool is_quasar() { return MockArch::arch == tt::ARCH::QUASAR; }

    // HAL processor type of each binary the kernel builds (BH compute: unpack, math, pack; Quasar
    // compute: one per TRISC slot in use).
    static std::vector<uint32_t> binary_processor_types(const Kernel& kernel) {
        std::vector<uint32_t> types;
        types.reserve(kernel.expected_num_binaries());
        for (int i = 0; i < kernel.expected_num_binaries(); i++) {
            types.push_back(kernel.get_kernel_processor_type(i));
        }
        return types;
    }

    Program build_program_from_spec(const ProgramSpec& spec) {
        distributed::MeshDevice& mesh_device = *devices_.at(0);
        return BuildProgramFromSpec(mesh_device, distributed::MeshCoordinateRange(mesh_device.shape()), spec);
    }

    // compile() alone: recipes need no allocation, so compile_and_allocate is not needed.
    std::shared_ptr<Kernel> compile_single_kernel_spec(KernelSpec kernel) {
        const KernelSpecName name = kernel.unique_id;
        Program program = build_program_from_spec(ProgramSpec{
            .name = "jit_build_single_kernel",
            .kernels = {std::move(kernel)},
            .work_units = {WorkUnitSpec{.name = "main", .kernels = {name}, .target_nodes = CoreCoord{0, 0}}},
        });
        program.impl().compile(devices_.at(0).get());
        return program.impl().get_kernel(0);
    }

    // Build state for one of the kernel's processors (a value from binary_processor_types()). Core
    // and class are derived from the kernel, so this works for any kernel type and architecture.
    const JitBuildState& kernel_build_state(const Kernel& kernel, uint32_t processor_id) {
        distributed::MeshDevice* device = devices_.at(0).get();
        const auto& hal = MetalContext::instance(kernel.get_context_id()).hal();
        const uint32_t core_idx = hal.get_programmable_core_type_index(kernel.get_kernel_programmable_core_type());
        const uint32_t class_idx = enchantum::to_underlying(kernel.get_kernel_processor_class());
        return MetalContext::instance(kernel.get_context_id())
            .build_env_manager()
            .get_kernel_build_state(device->build_id(), core_idx, class_idx, processor_id);
    }

    std::string recipe_cflags(const std::shared_ptr<Kernel>& kernel, uint32_t processor_id) {
        const JitBuildState& build_state = kernel_build_state(*kernel, processor_id);
        return build_state.export_target_recipe(kernel.get()).cflags;
    }
};

#define JIT_BUILD_SKIP_ON_QUASAR(reason)            \
    do {                                            \
        if (this->is_quasar()) {                    \
            GTEST_SKIP() << "Quasar: " << (reason); \
        }                                           \
    } while (0)

}  // namespace tt::tt_metal
