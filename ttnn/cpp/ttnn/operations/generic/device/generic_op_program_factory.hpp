// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include "generic_op_device_operation_types.hpp"
#include "ttnn/distributed/types.hpp"

namespace ttnn::operations::generic::program {

struct GenericMeshDescriptorFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);

    // The caller's descriptor for a cached program, by reference: on a cache hit without buffer bindings the adapter
    // applies it to the program in place instead of copying it through create_descriptor first.
    static const tt::tt_metal::ProgramDescriptor& descriptor_for(
        const operation_attributes_t& operation_attributes,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);
};

// One ProgramDescriptor for every device of the mesh (SPMD): described once, without a dispatch coordinate, so the mesh
// adapter builds one program per mesh range instead of one per device, and a cache hit patches and enqueues that one
// program instead of 32 on a Galaxy. Selected when the MeshProgramDescriptor has a single entry covering the whole mesh.
struct GenericSpmdDescriptorFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value);

    // The caller's descriptor for a cached program, by reference: on a cache hit without buffer bindings the adapter
    // applies it to the program in place instead of copying it through create_descriptor first.
    static const tt::tt_metal::ProgramDescriptor& descriptor_for(
        const operation_attributes_t& operation_attributes,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);
};

// One ProgramDescriptor per device that differ only in runtime-arg values (a peer chip, a fabric route): merged into one
// program per mesh range with per-device runtime args (ttnn::merge_per_device_program_descriptors), so a cache hit
// enqueues one program instead of one per device; when they differ in more than values the adapter keeps one program per
// device. The merged path never rebuilds on a cache hit, and these descriptors carry raw addresses, not buffer bindings,
// so it is selected only when every descriptor sets custom_program_hash: the caller then promises equal hashes mean equal
// descriptors (every address and value), so a hit has nothing to update.
struct GenericMergedMeshDescriptorFactory {
    static constexpr bool merge_per_device_programs = true;
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

}  // namespace ttnn::operations::generic::program
