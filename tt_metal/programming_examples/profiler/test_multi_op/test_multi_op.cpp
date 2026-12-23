// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/observability/profiler/device_profiler.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>

using namespace tt;
using namespace tt::tt_metal;

// Local constant for profiler example
constexpr uint32_t OP_COUNT = 1000;

void RunCustomCycle(const std::shared_ptr<distributed::MeshDevice>& mesh_device, int fastDispatch) {
    CoreCoord compute_with_storage_size = mesh_device->compute_with_storage_grid_size();
    CoreCoord start_core = {0, 0};
    CoreCoord end_core = {compute_with_storage_size.x - 1, compute_with_storage_size.y - 1};
    CoreRange all_cores(start_core, end_core);

    for (int i = 0; i < fastDispatch; i++) {
        // Mesh workload + device range span the mesh; program encapsulates kernels
        distributed::MeshWorkload workload;
        distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(mesh_device->shape());
        tt_metal::Program program = tt_metal::CreateProgram(*mesh_device);

        tt_metal::CreateKernel(
            program,
            "tt_metal/programming_examples/profiler/test_multi_op/kernels/multi_op.cpp",
            all_cores,
            tt_metal::DataMovementConfig{
                .processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = tt_metal::NOC::RISCV_0_default});

        tt_metal::CreateKernel(
            program,
            "tt_metal/programming_examples/profiler/test_multi_op/kernels/multi_op.cpp",
            all_cores,
            tt_metal::DataMovementConfig{
                .processor = tt_metal::DataMovementProcessor::RISCV_1, .noc = tt_metal::NOC::RISCV_1_default});

        std::vector<uint32_t> trisc_kernel_args = {};
        tt_metal::CreateKernel(
            program,
            "tt_metal/programming_examples/profiler/test_multi_op/kernels/multi_op_compute.cpp",
            all_cores,
            tt_metal::ComputeConfig{.compile_args = trisc_kernel_args});

        program.set_runtime_id((i + 1));

        workload.add_program(device_range, std::move(program));
        // Enqueue the same mesh workload multiple times to generate profiler traffic
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload, false);
    }
}

int main(int argc, char** argv) {
    const uint32_t op_count = (argc > 1) ? std::stoi(argv[1]) : OP_COUNT;

    bool pass = true;

    try {
        ////////////////////////////////////////////////////////////////////////////
        //                      Device Setup
        ////////////////////////////////////////////////////////////////////////////
        int device_id = 0;
        std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(device_id);

        // Run 1
        RunCustomCycle(mesh_device, op_count);
        ReadMeshDeviceProfilerResults(*mesh_device);

        // Run 2
        RunCustomCycle(mesh_device, op_count);
        ReadMeshDeviceProfilerResults(*mesh_device);

        pass &= mesh_device->close();

    } catch (const std::exception& e) {
        pass = false;
        // Capture the exception error message
        fmt::print(stderr, "{}\n", e.what());
        // Capture system call errors that may have returned from driver/kernel
        fmt::print(stderr, "System error message: {}\n", std::strerror(errno));
    }

    if (pass) {
        fmt::print("Test Passed\n");
    } else {
        TT_THROW("Test Failed");
    }

    return 0;
}
