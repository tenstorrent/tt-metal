// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <utility>

#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>

#include "llk_device_fixture.hpp"
#include "tt_metal/tt_metal/debug_tools/debug_tools_fixture.hpp"

namespace tt::tt_metal {
namespace {

// The gates of the Blackhole matmul unpack's Auto TTSync rows: a kernel whose class rule keeps the polling unpack (here
// a 16-bit DEST) does not compile with a call or an init that names them (the static_asserts of
// llk_unpack_AB_matmul_api.h), and under LLK asserts a call that takes them after an init that polls trips an assert.
const std::string kKernel = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_ttsync_gate.cpp";

distributed::MeshWorkload make_workload(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    bool fp32_dest,
    std::map<std::string, std::string> defines) {
    const CoreCoord core{0, 0};
    Program program = CreateProgram(*mesh_device);
    for (const CBIndex cb : {CBIndex::c_0, CBIndex::c_1, CBIndex::c_16}) {
        const std::uint32_t tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);
        CreateCircularBuffer(
            program,
            core,
            CircularBufferConfig(2 * tile_bytes, {{cb, tt::DataFormat::Float16_b}}).set_page_size(cb, tile_bytes));
    }
    // HiFi4: the compute API passes the named value on to the LLK at this fidelity
    CreateKernel(
        program,
        kKernel,
        core,
        ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = fp32_dest, .defines = defines});

    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(distributed::MeshCoordinate(0, 0)), std::move(program));
    return workload;
}

// The build error of the kernel, empty if it builds and runs
std::string build_error(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    bool fp32_dest,
    const std::map<std::string, std::string>& defines) {
    try {
        distributed::MeshWorkload workload = make_workload(mesh_device, fp32_dest, defines);
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), workload, true);
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

using LLKMatmulTtsyncGateFixture = LLKBlackholeSingleCardFixture;

TEST_F(LLKMatmulTtsyncGateFixture, TtsyncInKernelThatPollsFailsToCompile) {
    const auto& mesh_device = this->devices_.front();

    // the kernels below name the rows legally: a 32-bit DEST takes them, a 16-bit DEST polls
    EXPECT_EQ(build_error(mesh_device, true, {{"TTSYNC_GATE_INIT", "1"}, {"TTSYNC_GATE_CALL", "1"}}), "");
    EXPECT_EQ(build_error(mesh_device, false, {{"TTSYNC_GATE_INIT", "0"}, {"TTSYNC_GATE_CALL", "0"}}), "");

    const std::string init_error =
        build_error(mesh_device, false, {{"TTSYNC_GATE_INIT", "1"}, {"TTSYNC_GATE_CALL", "0"}});
    EXPECT_NE(init_error.find("only a kernel the firmware restores may turn Auto TTSync on"), std::string::npos)
        << init_error;

    const std::string call_error =
        build_error(mesh_device, false, {{"TTSYNC_GATE_INIT", "0"}, {"TTSYNC_GATE_CALL", "1"}});
    EXPECT_NE(
        call_error.find("the ttsync matmul unpack runs only where every matmul init turns it on"), std::string::npos)
        << call_error;
}

class LLKMatmulTtsyncAssertFixture : public MeshWatcherFixture {
protected:
    bool skipped_ = false;
    bool llk_asserts_previous_ = false;
    std::chrono::duration<float> operation_timeout_previous_{};

    void SetUp() override {
        auto& context = MetalContext::instance();
        skipped_ = context.get_cluster().arch() != tt::ARCH::BLACKHOLE;
        if (skipped_) {
            GTEST_SKIP() << "The matmul unpack takes Auto TTSync rows on Blackhole only";
        }
        llk_asserts_previous_ = context.rtoptions().get_llk_asserts();
        context.rtoptions().set_llk_asserts(true);
        // without the assert the program may not end; the timeout fails the test instead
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

    void expect_unpack_assert(const std::map<std::string, std::string>& defines) {
        const auto& mesh_device = this->devices_.front();
        distributed::MeshWorkload workload = make_workload(mesh_device, true, defines);
        this->RunProgramExpectingWatcherError(mesh_device, workload);

        std::string exception;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (exception.empty() && std::chrono::steady_clock::now() < deadline) {
            exception = MetalContext::instance().watcher_server()->exception_message();
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        EXPECT_NE(exception.find("TRISC0 tripped an assert"), std::string::npos) << exception;
        EXPECT_NE(exception.find(kKernel), std::string::npos) << exception;
    }
};

// the assert of llk_unpack_AB_matmul_api.h: no compute API call runs, so matmul.h records nothing
TEST_F(LLKMatmulTtsyncAssertFixture, LlkTtsyncCallAfterPollingInitAsserts) {
    this->expect_unpack_assert({{"TTSYNC_GATE_LLK", "1"}, {"TTSYNC_GATE_INIT", "0"}, {"TTSYNC_GATE_CALL", "1"}});
}

// the assert of matmul_block in matmul.h: the second unpack init turns Auto TTSync on, which satisfies the assert below
// it, but matmul_block_init was given no mode
TEST_F(LLKMatmulTtsyncAssertFixture, MatmulBlockTtsyncCallAfterPollingBlockInitAsserts) {
    this->expect_unpack_assert(
        {{"TTSYNC_GATE_INIT", "0"},
         {"TTSYNC_GATE_LLK_INIT", "1"},
         {"TTSYNC_GATE_CALL", "1"},
         {"TTSYNC_GATE_UNPACK_ONLY", "1"}});
}

}  // namespace
}  // namespace tt::tt_metal
