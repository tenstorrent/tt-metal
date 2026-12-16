// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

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
    // This example demonstrates that though the RISC-V cores (both the data movement and compute cores) are RV32IM
    // and the Tensix relies on the SFPU and FPU attached to the compute cores to perform the bulk of the floating
    // point operations, it is still possible to operate on floating point data types directly on the RISC-V cores, as
    // they are fully programmable and the compiler can generate the necessary software floating point operations.

    if (std::getenv("TT_METAL_DPRINT_CORES") == nullptr) {
        fmt::print(
            "WARNING: Please set the environment variable TT_METAL_DPRINT_CORES to 0,0 to see the output of the Data "
            "Movement kernels.\n");
        fmt::print("WARNING: For example, export TT_METAL_DPRINT_CORES=0,0\n");
    }

    std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(0);
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);
    constexpr NodeCoord node = {0, 0};

    // A tensor of 32 floats in DRAM. TensorSpec describes its shape, data type, layout and where it lives.
    // In ROW_MAJOR layout each row is one page, so this tensor is a single 128-byte page.
    constexpr uint32_t num_floats = 32;
    const TensorSpec tensor_spec(
        Shape{1, num_floats},
        TensorLayout(
            DataType::FLOAT32,
            PageConfig(Layout::ROW_MAJOR),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
    MeshTensor dram_tensor = MeshTensor::allocate_on_device(*mesh_device, tensor_spec);

    // The kernel cannot work on DRAM directly: it copies the data into the node's SRAM (L1) first. A scratchpad is a
    // Program-scope piece of L1, private to the kernel that binds it, allocated by the runtime for every run.
    constexpr uint32_t page_size_bytes = num_floats * sizeof(float);
    ScratchpadSpec staging{
        .unique_id = ScratchpadSpecName{"staging"},
        .size_per_node = page_size_bytes,
    };

    // The kernel accesses the tensor and the scratchpad through bindings. The accessor names ("input", "staging")
    // become tensor::input and scratch::staging in the kernel source.
    KernelSpec reader{
        .unique_id = KernelSpecName{"reader"},
        .source = OVERRIDE_KERNEL_PREFIX "hello_world_datatypes_kernel/kernels/dataflow/float_dataflow_kernel.cpp",
        .scratchpad_bindings = {{.scratchpad_spec_name = ScratchpadSpecName{"staging"}, .accessor_name = "staging"}},
        .tensor_bindings = {{.tensor_parameter_name = TensorParamName{"input"}, .accessor_name = "input"}},
        .hw_config = CreateWriterDataMovementConfig(),  // data movement core 0 (RISCV_0)
    };

    ProgramSpec spec{
        .name = "hello_world_datatypes",
        .kernels = {reader},
        .scratchpads = {staging},
        // The program declares that it operates on a tensor with this spec; the actual tensor is passed at run time.
        .tensor_parameters = {TensorParameter{.unique_id = TensorParamName{"input"}, .spec = tensor_spec}},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {KernelSpecName{"reader"}}, .target_nodes = node}},
    };
    Program program(*mesh_device, spec);

    // ProgramRunArgs carries what may change from run to run: here, which tensor the program operates on.
    ProgramRunArgs run_args;
    run_args.tensor_args = {{TensorParamName{"input"}, TensorArgument{dram_tensor}}};
    program.set_program_run_args(run_args);

    // Upload float data to the DRAM tensor.
    std::vector<float> init_data(num_floats, 1.23f);
    cq.enqueue_write_tensor(HostTensor::from_vector(init_data, tensor_spec), dram_tensor);

    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
    fmt::print("Hello, Core {{0, 0}} on Device 0, please handle the data.\n");

    distributed::Finish(cq);
    fmt::print("Thank you, Core {{0, 0}} on Device 0, for handling the data.\n");
    mesh_device->close();
    return 0;
}
