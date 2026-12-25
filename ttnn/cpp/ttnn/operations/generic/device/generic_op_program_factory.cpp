// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "generic_op_program_factory.hpp"

#include <tt_stl/assert.hpp>

namespace ttnn::operations::generic::program {
using namespace tt::tt_metal;

tt::tt_metal::ProgramDescriptor GenericMeshDescriptorFactory::create_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& /*tensor_args*/,
    tensor_return_value_t& /*tensor_return_value*/,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    const auto& mesh_programs = operation_attributes.mesh_programs;
    TT_FATAL(!mesh_programs.empty(), "generic_op: MeshProgramDescriptor.mesh_programs must not be empty");

    if (mesh_dispatch_coordinate.has_value()) {
        const auto& coord = mesh_dispatch_coordinate.value();
        for (const auto& [range, desc] : mesh_programs) {
            if (range.contains(coord)) {
                return desc;
            }
        }
        // No mesh_program covers this coordinate. Return an empty descriptor
        return tt::tt_metal::ProgramDescriptor{};
    }

    TT_FATAL(
        mesh_programs.size() == 1,
        "generic_op: multiple mesh_program entries ({}) require per-coordinate mesh dispatch",
        mesh_programs.size());
    return mesh_programs.front().second;
}

const tt::tt_metal::ProgramDescriptor& GenericMeshDescriptorFactory::descriptor_for(
    const operation_attributes_t& operation_attributes,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    const auto& mesh_programs = operation_attributes.mesh_programs;
    TT_FATAL(!mesh_programs.empty(), "generic_op: MeshProgramDescriptor.mesh_programs must not be empty");
    if (mesh_dispatch_coordinate.has_value()) {
        for (const auto& [range, desc] : mesh_programs) {
            if (range.contains(*mesh_dispatch_coordinate)) {
                return desc;
            }
        }
        TT_THROW("generic_op: no mesh_program covers the dispatch coordinate of a cached program");
    }
    TT_FATAL(
        mesh_programs.size() == 1,
        "generic_op: multiple mesh_program entries ({}) require per-coordinate mesh dispatch",
        mesh_programs.size());
    return mesh_programs.front().second;
}

tt::tt_metal::ProgramDescriptor GenericSpmdDescriptorFactory::create_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& /*tensor_args*/,
    tensor_return_value_t& /*tensor_return_value*/) {
    const auto& mesh_programs = operation_attributes.mesh_programs;
    TT_FATAL(mesh_programs.size() == 1, "generic_op: the SPMD factory takes exactly one mesh_program entry");
    return mesh_programs.front().second;
}

const tt::tt_metal::ProgramDescriptor& GenericSpmdDescriptorFactory::descriptor_for(
    const operation_attributes_t& operation_attributes,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    const auto& mesh_programs = operation_attributes.mesh_programs;
    TT_FATAL(mesh_programs.size() == 1, "generic_op: the SPMD factory takes exactly one mesh_program entry");
    return mesh_programs.front().second;
}

tt::tt_metal::WorkloadDescriptor GenericMergedMeshDescriptorFactory::create_workload_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& /*tensor_args*/,
    tensor_return_value_t& /*tensor_return_value*/,
    const ttnn::MeshCoordinateRangeSet& /*tensor_coords*/) {
    tt::tt_metal::WorkloadDescriptor workload;
    workload.programs.reserve(operation_attributes.mesh_programs.size());
    for (const auto& [range, descriptor] : operation_attributes.mesh_programs) {
        workload.programs.push_back(tt::tt_metal::WorkloadDescriptor::PerCoordProgram{range, descriptor});
    }
    return workload;
}
}  // namespace ttnn::operations::generic::program
