// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "generic_op.hpp"
#include "device/generic_op_device_operation.hpp"
#include "device/generic_program_spec_device_operation.hpp"

namespace ttnn {

namespace {

// Runs the same program on every device of the tensors' mesh (SPMD).
tt::tt_metal::experimental::MeshProgramDescriptor make_spmd_mesh_program_descriptor(
    const std::vector<Tensor>& io_tensors, const tt::tt_metal::ProgramDescriptor& program_descriptor) {
    TT_FATAL(!io_tensors.empty(), "io_tensors must not be empty");
    auto* mesh_device = io_tensors.front().device();
    TT_FATAL(mesh_device != nullptr, "Tensor must be on a device");

    tt::tt_metal::experimental::MeshProgramDescriptor mesh_program_descriptor;
    mesh_program_descriptor.mesh_programs.emplace_back(
        ttnn::MeshCoordinateRange(mesh_device->shape()), program_descriptor);
    return mesh_program_descriptor;
}

}  // namespace

Tensor generic_op(
    const std::vector<Tensor>& io_tensors,
    const tt::tt_metal::experimental::MeshProgramDescriptor& mesh_program_descriptor) {
    return ttnn::prim::generic_op(
        io_tensors, ttnn::operations::generic::operation_attributes_t{.program = mesh_program_descriptor});
}

Tensor generic_op(const std::vector<Tensor>& io_tensors, const tt::tt_metal::ProgramDescriptor& program_descriptor) {
    return generic_op(io_tensors, make_spmd_mesh_program_descriptor(io_tensors, program_descriptor));
}

Tensor generic_op(
    const std::vector<Tensor>& io_tensors,
    const tt::tt_metal::ProgramSpec& spec,
    const tt::tt_metal::ProgramRunArgs& run_args,
    const tt::tt_metal::Table<tt::tt_metal::TensorParamName, uint32_t>& tensor_args) {
    return ttnn::prim::generic_op(
        io_tensors,
        ttnn::operations::generic::operation_attributes_t{
            .program = ttnn::operations::generic::SpecProgram{
                .spec = spec, .run_args = run_args, .tensor_arg_indices = tensor_args}});
}

namespace experimental {

void prepare_generic_op(
    const std::vector<Tensor>& io_tensors,
    const tt::tt_metal::experimental::MeshProgramDescriptor& mesh_program_descriptor) {
    ttnn::prim::prepare_generic_op(
        io_tensors, ttnn::operations::generic::operation_attributes_t{.program = mesh_program_descriptor});
}

void prepare_generic_op(
    const std::vector<Tensor>& io_tensors, const tt::tt_metal::ProgramDescriptor& program_descriptor) {
    prepare_generic_op(io_tensors, make_spmd_mesh_program_descriptor(io_tensors, program_descriptor));
}

// The Python binding calls the ttnn::prim functions directly, with the tensor views it reads from Python run args, so
// anything both need belongs there, not here.
Tensor generic_op(const std::vector<Tensor>& io_tensors, const ProgramSpec& spec, const ProgramRunArgs& run_args) {
    return ttnn::prim::generic_op(io_tensors, spec, run_args);
}

Tensor generic_op(
    const std::vector<Tensor>& io_tensors,
    const MeshProgramSpec& mesh_program_spec,
    const MeshProgramRunArgs& mesh_run_args) {
    return ttnn::prim::generic_op(io_tensors, mesh_program_spec.programs, mesh_run_args.programs);
}

void prepare_generic_op(
    const std::vector<Tensor>& io_tensors, const ProgramSpec& spec, const ProgramRunArgs& run_args) {
    ttnn::prim::prepare_generic_op(io_tensors, spec, run_args);
}

void prepare_generic_op(
    const std::vector<Tensor>& io_tensors,
    const MeshProgramSpec& mesh_program_spec,
    const MeshProgramRunArgs& mesh_run_args) {
    ttnn::prim::prepare_generic_op(io_tensors, mesh_program_spec.programs, mesh_run_args.programs);
}

uint64_t compute_program_spec_hash(const ProgramSpec& spec) {
    return ttnn::operations::generic::compute_program_spec_hash(spec);
}

ttnn::device_operation::CompiledProgram compile_generic_op(
    const std::vector<Tensor>& io_tensors,
    const tt::tt_metal::experimental::MeshProgramDescriptor& mesh_program_descriptor) {
    return ttnn::prim::compile_generic_op(
        io_tensors, ttnn::operations::generic::operation_attributes_t{.program = mesh_program_descriptor});
}

ttnn::device_operation::CompiledProgram compile_generic_op(
    const std::vector<Tensor>& io_tensors, const tt::tt_metal::ProgramDescriptor& program_descriptor) {
    return compile_generic_op(io_tensors, make_spmd_mesh_program_descriptor(io_tensors, program_descriptor));
}

Tensor run_compiled_program(
    ttnn::device_operation::CompiledProgram& compiled,
    const std::vector<Tensor>& io_tensors,
    const tt::tt_metal::experimental::MeshProgramDescriptor& mesh_program_descriptor,
    const tt::tt_metal::experimental::KernelConfigBuffer* kernel_config_buffer) {
    return ttnn::prim::run_compiled_generic_op(
        compiled,
        io_tensors,
        ttnn::operations::generic::operation_attributes_t{.program = mesh_program_descriptor},
        kernel_config_buffer);
}

Tensor run_compiled_program(
    ttnn::device_operation::CompiledProgram& compiled,
    const std::vector<Tensor>& io_tensors,
    const tt::tt_metal::ProgramDescriptor& program_descriptor,
    const tt::tt_metal::experimental::KernelConfigBuffer* kernel_config_buffer) {
    return run_compiled_program(
        compiled, io_tensors, make_spmd_mesh_program_descriptor(io_tensors, program_descriptor), kernel_config_buffer);
}

}  // namespace experimental

}  // namespace ttnn
