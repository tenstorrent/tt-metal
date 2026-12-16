// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <utility>
#include <vector>

#include <fmt/base.h>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/memory/tensor/host_tensor.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

using namespace tt::tt_metal;

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

int main() {
    // Ensure printing from kernel is enabled (so we can see the output of the Data Movement kernels).
    if (std::getenv("TT_METAL_DPRINT_CORES") == nullptr) {
        fmt::print(
            "WARNING: Please set the environment variable TT_METAL_DPRINT_CORES to 0,0 to see the output of the Data "
            "Movement kernels.\n");
        fmt::print("WARNING: For example, export TT_METAL_DPRINT_CORES=0,0\n");
    }

    // A MeshDevice is a software concept that allows developers to virtualize a cluster of connected devices as a
    // single object, maintaining uniform memory and runtime state across all physical devices. A unit mesh is a 1x1
    // MeshDevice that allows users to interface with a single physical device.
    std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(0);

    // In Metalium, submitting operations to the device is done through a command queue. This includes
    // uploading/downloading data to/from the device, and executing programs.
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);

    // We will only be using one Tensix node (core) for this example. As Tenstorrent processors are a 2D grid of
    // nodes, we can specify the node coordinates as (0, 0).
    constexpr NodeCoord node = {0, 0};

    // Device memory holding user data is described by tensors. Each of our tensors holds a single uint32 in DRAM.
    // The TensorSpec describes the shape, the data type, the layout (ROW_MAJOR: one row per page) and the memory
    // (interleaved across the DRAM banks).
    const TensorSpec int_spec(
        Shape{1, 1},
        TensorLayout(
            DataType::UINT32,
            PageConfig(Layout::ROW_MAJOR),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
    MeshTensor src0_tensor = MeshTensor::allocate_on_device(*mesh_device, int_spec);
    MeshTensor src1_tensor = MeshTensor::allocate_on_device(*mesh_device, int_spec);
    MeshTensor dst_tensor = MeshTensor::allocate_on_device(*mesh_device, int_spec);

    // Upload the inputs. enqueue_write_tensor is non-blocking: commands on the queue execute in FIFO order, so the
    // data lands before the program below runs.
    const std::vector<uint32_t> src0_vec = {14};
    const std::vector<uint32_t> src1_vec = {7};
    cq.enqueue_write_tensor(HostTensor::from_vector(src0_vec, int_spec), src0_tensor);
    cq.enqueue_write_tensor(HostTensor::from_vector(src1_vec, int_spec), src1_tensor);

    // As the Tensix node does not compute on DRAM directly, the kernel copies the inputs into its SRAM (L1) first,
    // and stages the result there before writing it back. Scratchpads are Program-scope L1 allocations, private to the
    // kernel that binds them; the runtime allocates them for every run of the program.
    auto make_scratchpad = [](const char* name) {
        return ScratchpadSpec{.unique_id = ScratchpadSpecName{name}, .size_per_node = sizeof(uint32_t)};
    };

    // The kernel (code that runs on the Tensix node) performs the addition of the 2 integers.
    // The Data Movement cores are the cores that read/write data from/to DRAM, so we use one of them here. In
    // practice, you would perform the addition in a compute kernel, which has access to much more powerful vector and
    // matrix engines. But the Data Movement cores are still fully capable of simple arithmetic like addition. Just
    // slower.
    //
    // Bindings give the kernel access to the program's resources and parameters. Each accessor name becomes a
    // token in the kernel source: scratch::src0, tensor::src0, ...
    KernelSpec kernel{
        .unique_id = KernelSpecName{"add_in_riscv"},
        .source = OVERRIDE_KERNEL_PREFIX "add_2_integers_in_riscv/kernels/reader_writer_add_in_riscv.cpp",
        .scratchpad_bindings =
            {
                {.scratchpad_spec_name = ScratchpadSpecName{"src0_l1"}, .accessor_name = "src0"},
                {.scratchpad_spec_name = ScratchpadSpecName{"src1_l1"}, .accessor_name = "src1"},
                {.scratchpad_spec_name = ScratchpadSpecName{"dst_l1"}, .accessor_name = "dst"},
            },
        .tensor_bindings =
            {
                {.tensor_parameter_name = TensorParamName{"src0"}, .accessor_name = "src0"},
                {.tensor_parameter_name = TensorParamName{"src1"}, .accessor_name = "src1"},
                {.tensor_parameter_name = TensorParamName{"dst"}, .accessor_name = "dst"},
            },
        .hw_config = CreateWriterDataMovementConfig(),  // data movement core 0 (RISCV_0)
    };

    // The ProgramSpec puts it all together. Tensor parameters declare what kind of tensors the program operates on;
    // the actual tensors are passed with each run (see ProgramRunArgs below), so the same program can be re-run on
    // different data.
    ProgramSpec spec{
        .name = "add_2_integers_in_riscv",
        .kernels = {kernel},
        .scratchpads = {make_scratchpad("src0_l1"), make_scratchpad("src1_l1"), make_scratchpad("dst_l1")},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = TensorParamName{"src0"}, .spec = int_spec},
                TensorParameter{.unique_id = TensorParamName{"src1"}, .spec = int_spec},
                TensorParameter{.unique_id = TensorParamName{"dst"}, .spec = int_spec},
            },
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {KernelSpecName{"add_in_riscv"}}, .target_nodes = node}},
    };
    Program program(*mesh_device, spec);

    ProgramRunArgs run_args;
    run_args.tensor_args = {
        {TensorParamName{"src0"}, TensorArgument{src0_tensor}},
        {TensorParamName{"src1"}, TensorArgument{src1_tensor}},
        {TensorParamName{"dst"}, TensorArgument{dst_tensor}},
    };
    program.set_program_run_args(run_args);

    // A MeshWorkload is a collection of programs that are executed on a MeshDevice. The devices a program runs on
    // are given by a MeshCoordinateRange: here, the whole (1x1) mesh.
    // Setting blocking=false returns immediately; commands on the queue execute in FIFO order.
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);

    // Read the result back to host. The read blocks by default, and as the queue executes in order, it will not run
    // before the kernel finishes.
    std::vector<uint32_t> result_vec = cq.enqueue_read_tensor(dst_tensor).to_vector<uint32_t>();
    if (result_vec.size() != 1) {
        fmt::print(stderr, "Error: Expected result vector size of 1, got {}\n", result_vec.size());
        mesh_device->close();
        return -1;
    }
    if (result_vec[0] != 21) {
        fmt::print(stderr, "Error: Expected result of 21, got {}\n", result_vec[0]);
        mesh_device->close();
        return -1;
    }

    fmt::print("Success: Result is {}\n", result_vec[0]);
    mesh_device->close();
    return 0;
}
