// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Example test for im2col address generation using the Quasar hardware address generator.

#include <cstdint>
#include "device_fixture.hpp"
#include "dm_common.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

namespace tt::tt_metal {

using namespace tt::test_utils;

namespace unit_tests::dm::quasar_im2col {

bool should_skip_test() { return tt::get_arch_from_string(tt::test_utils::get_umd_arch_name()) != tt::ARCH::QUASAR; }

// The kernel runs `num_threads` threads; only thread `target_thread` (on DM2 + target_thread) works.
bool run_im2col_test(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const std::string& kernel_path,
    uint32_t num_of_addresses,
    uint32_t num_threads = 1,
    uint32_t target_thread = 0) {
    const KernelSpecName DM_KERNEL{"addrgen"};
    const NodeCoord node{0, 0};
    // The running DM writes its index to the first unreserved L1 word; these kernels write no other L1.
    const auto marker_addr = static_cast<uint32_t>(get_l1_address_and_size(*mesh_device).base_address);
    std::vector<uint32_t> marker_init = {0xFFFFFFFF};
    slow_dispatch::WriteToL1(*mesh_device, node, marker_addr, marker_init);

    KernelSpec dm_kernel_spec{
        .unique_id = DM_KERNEL,
        .source = kernel_path,
        .num_threads = num_threads,
        .compile_time_args = {{"num_of_addresses", num_of_addresses}},
        .runtime_arg_schema = {.runtime_arg_names = {"target_thread_id", "marker_addr"}},
        .hw_config = DataMovementHardwareConfig{},
    };

    WorkUnitSpec main_wu{
        .name = "main",
        .kernels = {DM_KERNEL},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "im2col",
        .kernels = {dm_kernel_spec},
        .work_units = {main_wu},
    };
    Program program(*mesh_device, spec);

    ProgramRunArgs params;
    params.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = DM_KERNEL,
        .runtime_arg_values =
            MakeRuntimeArgsForSingleNode(node, {{"target_thread_id", target_thread}, {"marker_addr", marker_addr}}),
    }};
    program.set_program_run_args(params);

    distributed::MeshWorkload workload;
    distributed::MeshCoordinateRange device_range(mesh_device->shape());
    workload.add_program(device_range, std::move(program));

    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, workload, true);
    expect_kernel_ran_on_dm(*mesh_device, node, marker_addr, kFirstUserDm + target_thread);

    return true;
}

constexpr auto kIm2Col =
    "tests/tt_metal/tt_metal/data_movement/quasar_examples/quasar_im2col/kernels/addrgen_im2col_example.cpp";
constexpr auto kIm2ColDilation1 =
    "tests/tt_metal/tt_metal/data_movement/quasar_examples/quasar_im2col/kernels/addrgen_im2col_dilation1_example.cpp";

}  // namespace unit_tests::dm::quasar_im2col

// =============================================================================
// Test Suite: Quasar Im2Col Address Generator
// =============================================================================

class QuasarIm2ColOps : public MeshDeviceSingleCardFixture {};

TEST_F(QuasarIm2ColOps, Im2Col_FullImage) {
    if (unit_tests::dm::quasar_im2col::should_skip_test()) {
        GTEST_SKIP() << "Test requires Quasar";
    }
    // Image 6x7, kernel 3x3, dil_w=2: 3 vert x 3 horz x 9 patch = 81 total addresses
    EXPECT_TRUE(
        unit_tests::dm::quasar_im2col::run_im2col_test(devices_[0], unit_tests::dm::quasar_im2col::kIm2Col, 81));
}

TEST_F(QuasarIm2ColOps, Im2Col_Dilation1) {
    if (unit_tests::dm::quasar_im2col::should_skip_test()) {
        GTEST_SKIP() << "Test requires Quasar";
    }
    // Image 4x5, kernel 3x3: matrix_size(20) * kH*kW(9) = 180 total addresses
    EXPECT_TRUE(unit_tests::dm::quasar_im2col::run_im2col_test(
        devices_[0], unit_tests::dm::quasar_im2col::kIm2ColDilation1, 180));
}

// Both im2col cases on each user DM in turn.
TEST_F(QuasarIm2ColOps, EveryDm) {
    using namespace unit_tests::dm;
    using namespace unit_tests::dm::quasar_im2col;
    if (should_skip_test()) {
        GTEST_SKIP() << "Test requires Quasar";
    }
    for (uint32_t dm = kFirstUserDm; dm < kFirstUserDm + kNumUserDms; dm++) {
        SCOPED_TRACE("DM" + std::to_string(dm));
        const uint32_t target = dm - kFirstUserDm;
        EXPECT_TRUE(run_im2col_test(devices_[0], kIm2Col, 81, kNumUserDms, target));
        EXPECT_TRUE(run_im2col_test(devices_[0], kIm2ColDilation1, 180, kNumUserDms, target));
    }
}

}  // namespace tt::tt_metal
