// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <stdexcept>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "device_fixture.hpp"

namespace tt::tt_metal {
// The subject of this test is a check that only the Gen 1 CreateKernel entry point makes
// (ValidateKernelConfigDefines in tt_metal/impl/host_api/tt_metal.cpp): a define value with an embedded NUL
// character is rejected with std::invalid_argument. The Metal 2.0 path has no such check (the Program constructor
// accepts the same defines in KernelSpec::compiler_options without throwing), so there is nothing to port it to.
// CreateKernel makes the check before it constructs a kernel, so the test also runs on Quasar, which only rejects
// Gen 1 kernels once they are constructed.
TEST_F(MeshDispatchFixture, CreateKernelRejectsNullCharInDefineValue) {
    Program program = CreateProgram(*this->devices_[0]);
    DataMovementConfig config{
        .defines = {
            {"UPSTREAM_NOC_X", "1"},
            {"UPSTREAM_NOC_Y", "0"},
            {"MY_NOC_X", "1"},
            {"MY_NOC_Y", "0"},
            {"DOWNSTREAM_NOC_X", {0}},  // oops, should be a string
            {"DOWNSTREAM_NOC_Y", {0}},  // oops, should be a string
        }};

    EXPECT_THROW(
        CreateKernel(program, "tests/tt_metal/tt_metal/test_kernels/misc/compile_defines.cpp", CoreCoord{0, 0}, config),
        std::invalid_argument);
}
}  // namespace tt::tt_metal
