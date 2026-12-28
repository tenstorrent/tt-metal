// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Tests that kernels compile only with a valid TensorAccessorArgs config word (mock Wormhole).

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <cstdint>
#include <exception>

#include <hostdevcommon/memory_type.hpp>
#include <hostdevcommon/tensor_accessor/arg_config.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "hostdev/tensor_accessor_memory_type.hpp"

#include "impl/program/program_impl.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"

namespace tt::tt_metal::experimental {
namespace {

using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::ProgramSpecTestGen1;

class TensorAccessorArgsConfigTest : public ProgramSpecTestGen1 {
protected:
    // Compiles a kernel that reads `args_config` as the first word of its TensorAccessorArgs.
    void compile_kernel(uint32_t args_config) {
        constexpr uint32_t page_size = 1024;

        auto dm_kernel = MakeMinimalGen1DMKernel("dm_kernel");
        dm_kernel.source = KernelSpec::SourceCode{R"(
#include "api/tensor/tensor_accessor_args.h"
void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0, 0>();
    static_assert(!args.is_sharded);
}
)"};
        dm_kernel.advanced_options.compile_time_varargs = {args_config, page_size};

        const ProgramSpec spec{
            .name = "tensor_accessor_args_config",
            .kernels = {dm_kernel},
            .work_units = {MakeMinimalWorkUnit("work_unit", NodeCoord{0, 0}, {"dm_kernel"})},
        };

        Program program(*mesh_device_, spec);
        program.impl().compile(mesh_device_.get());
    }

    void expect_compile_error(uint32_t args_config, const char* message) {
        EXPECT_THAT(
            [&] { compile_kernel(args_config); },
            ::testing::ThrowsMessage<std::exception>(::testing::HasSubstr(message)));
    }
};

TEST_F(TensorAccessorArgsConfigTest, CPU_AcceptsSupportedMemoryTypes) {
    for (const auto memory_type : {MemoryType::Sram, MemoryType::Dram}) {
        const auto args_config = tensor_accessor::set_memory_type(tensor_accessor::ArgConfig::None, memory_type);
        EXPECT_NO_THROW(compile_kernel(args_config.raw()));
    }
}

TEST_F(TensorAccessorArgsConfigTest, CPU_RejectsUnknownBits) {
    // Bit 1 is unused, and bit 16 is the first one after the memory type.
    for (const uint32_t bit : {1u, 16u}) {
        expect_compile_error(1u << bit, "Unknown bits in args_config");
    }
}

TEST_F(TensorAccessorArgsConfigTest, CPU_RejectsUnsupportedMemoryType) {
    const auto unsupported = static_cast<MemoryType>(0xFF);
    const auto args_config = tensor_accessor::set_memory_type(tensor_accessor::ArgConfig::None, unsupported);
    expect_compile_error(args_config.raw(), "Unsupported memory type in args_config");
}

}  // namespace
}  // namespace tt::tt_metal::experimental
