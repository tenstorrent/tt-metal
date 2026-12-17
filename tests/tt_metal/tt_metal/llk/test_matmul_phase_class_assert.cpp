// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>

#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>

#include "tt_metal/tt_metal/debug_tools/debug_tools_fixture.hpp"

namespace tt::tt_metal {
namespace {

// The matmul init of a Blackhole HiFi4 kernel with a block float cb drops fidelity phases for its cbs' formats and
// records their format class. Under LLK asserts, matmul_block checks its cbs against that class
// (matmul_phase_class_check in llk_math_matmul_phases.h). The watcher reports the assert, so a tripped check fails the
// program instead of hanging it.
class LLKMatmulPhaseClassAssertFixture : public MeshWatcherFixture {
protected:
    bool skipped_ = false;
    bool llk_asserts_previous_ = false;
    std::chrono::duration<float> operation_timeout_previous_{};

    void SetUp() override {
        auto& context = MetalContext::instance();
        skipped_ = context.get_cluster().arch() != tt::ARCH::BLACKHOLE;
        if (skipped_) {
            GTEST_SKIP() << "Only Blackhole matmul inits drop fidelity phases";
        }
        llk_asserts_previous_ = context.rtoptions().get_llk_asserts();
        context.rtoptions().set_llk_asserts(true);
        // without the assert the math thread would wait for operands forever; the timeout fails the test instead
        operation_timeout_previous_ = context.rtoptions().get_timeout_duration_for_operations();
        context.rtoptions().set_timeout_duration_for_operations(std::chrono::seconds(30));
        MeshWatcherFixture::SetUp();
    }

    void TearDown() override {
        if (skipped_) {
            return;
        }
        MeshWatcherFixture::TearDown();
        MetalContext::instance().rtoptions().set_llk_asserts(llk_asserts_previous_);
        MetalContext::instance().rtoptions().set_timeout_duration_for_operations(operation_timeout_previous_);
    }
};

TEST_F(LLKMatmulPhaseClassAssertFixture, MatmulBlockOnCbsOfAnotherFormatClassAsserts) {
    const auto& mesh_device = this->devices_.front();
    const CoreCoord core{0, 0};
    Program program = CreateProgram(*mesh_device);

    const auto create_cb = [&](CBIndex cb, tt::DataFormat format) {
        const std::uint32_t tile_bytes = tt::tile_size(format);
        CreateCircularBuffer(
            program, core, CircularBufferConfig(2 * tile_bytes, {{cb, format}}).set_page_size(cb, tile_bytes));
    };
    create_cb(CBIndex::c_0, tt::DataFormat::Bfp8_b);
    create_cb(CBIndex::c_1, tt::DataFormat::Float16_b);
    create_cb(CBIndex::c_2, tt::DataFormat::Float16_b);
    create_cb(CBIndex::c_3, tt::DataFormat::Bfp8_b);
    create_cb(CBIndex::c_16, tt::DataFormat::Float16_b);

    const std::string kernel = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_phase_class_assert.cpp";
    const KernelHandle compute =
        CreateKernel(program, kernel, core, ComputeConfig{.math_fidelity = MathFidelity::HiFi4});
    SetRuntimeArgs(program, compute, core, {0});

    distributed::MeshWorkload workload;
    const auto device_range = distributed::MeshCoordinateRange(distributed::MeshCoordinate(0, 0));
    workload.add_program(device_range, std::move(program));
    auto& workload_program = workload.get_programs().at(device_range);

    // the init's cbs, other cbs of its class, and cbs of another class with their own init: none of them asserts
    for (const std::uint32_t call : {0u, 1u, 2u}) {
        SetRuntimeArgs(workload_program, compute, core, {call});
        this->RunProgram(mesh_device, workload, true);
        ASSERT_TRUE(MetalContext::instance().watcher_server()->exception_message().empty())
            << "call " << call << ": " << MetalContext::instance().watcher_server()->exception_message();
    }

    // cbs of another format class without an init
    SetRuntimeArgs(workload_program, compute, core, {3});
    this->RunProgramExpectingWatcherError(mesh_device, workload);

    std::string exception;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (exception.empty() && std::chrono::steady_clock::now() < deadline) {
        exception = MetalContext::instance().watcher_server()->exception_message();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    EXPECT_NE(exception.find("TRISC1 tripped an assert"), std::string::npos) << exception;
    EXPECT_NE(exception.find(kernel), std::string::npos) << exception;
}

}  // namespace
}  // namespace tt::tt_metal
