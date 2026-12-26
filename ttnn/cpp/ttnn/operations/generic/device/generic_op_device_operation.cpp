// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/device_operation.hpp"
#include "generic_op_device_operation.hpp"
#include "generic_op_device_operation_types.hpp"

#include <tt_stl/reflection.hpp>

#include <algorithm>
#include <cstdlib>
#include <string_view>

namespace ttnn::operations::generic {

using namespace tt::tt_metal;

void verify_no_duplicate_mesh_coord_ranges(
    const tt::tt_metal::experimental::MeshProgramDescriptor::MeshPrograms& mesh_programs) {
    for (size_t i = 0; i < mesh_programs.size(); ++i) {
        const auto& range_i = mesh_programs[i].first;
        for (size_t j = i + 1; j < mesh_programs.size(); ++j) {
            const auto& range_j = mesh_programs[j].first;
            TT_FATAL(
                !range_i.intersects(range_j),
                "Overlapping MeshCoordinateRange found in MeshProgramDescriptor: {} overlaps {}",
                range_i,
                range_j);
        }
    }
}

void GenericOpDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attributes, const tensor_args_t& /*tensor_args*/) {
    verify_no_duplicate_mesh_coord_ranges(attributes.mesh_programs);
}

void GenericOpDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attributes, const tensor_args_t& /*tensor_args*/) {
    verify_no_duplicate_mesh_coord_ranges(attributes.mesh_programs);
}

GenericOpDeviceOperation::program_factory_t GenericOpDeviceOperation::select_program_factory(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    static const bool per_chip = [] {
        const char* v = std::getenv("TT_GENERIC_OP_PER_CHIP");
        return v != nullptr && std::string_view(v) == "1";
    }();
    const auto& mesh_programs = attributes.mesh_programs;
    auto* mesh_device = tensor_args.output_tensor.device();
    if (!per_chip && mesh_programs.size() == 1 && mesh_device != nullptr &&
        mesh_programs.front().first == ttnn::MeshCoordinateRange(mesh_device->shape())) {
        return program::GenericSpmdDescriptorFactory{};
    }
    if (!per_chip && mesh_programs.size() > 1 &&
        std::all_of(mesh_programs.begin(), mesh_programs.end(), [](const auto& entry) {
            return entry.first.shape().mesh_size() == 1 && entry.second.custom_program_hash.has_value();
        })) {
        return program::GenericMergedMeshDescriptorFactory{};
    }
    return program::GenericMeshDescriptorFactory{};
}

spec_return_value_t GenericOpDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    // User has to do this. Just referencing last element (preallocated output tensor).
    return tensor_args.output_tensor.tensor_spec();
}

tensor_return_value_t GenericOpDeviceOperation::create_output_tensors(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
    // Don't create anything, user is passing output tensor.
    return tensor_args.output_tensor;
}

ttsl::hash::hash_t compute_program_descriptor_hash(const tt::tt_metal::ProgramDescriptor& program_descriptor) {
    if (program_descriptor.custom_program_hash) {
        return *program_descriptor.custom_program_hash;
    }

    auto hash_kernel = [&](const KernelDescriptor& kernel) -> size_t {
        return ttsl::hash::hash_objects_with_default_seed(
            kernel.kernel_source,
            kernel.source_type,
            kernel.core_ranges,
            kernel.compile_time_args,
            kernel.named_compile_time_args,
            kernel.defines,
            kernel.opt_level.has_value(),
            kernel.opt_level.value_or(KernelBuildOptLevel{}),
            kernel.compiler_include_paths,
            kernel.common_runtime_args.size(),
            // Blaze-only experimental named args (issue #50953): hash the FULL named-RT-arg schema
            // (names/lengths/dispatch across all 4 variants), NOT values. Replaces the previous
            // partial hashing that used .size() of only 3 of 4 variants and never the names.
            tt::tt_metal::experimental::blaze::hash_named_args_schema(kernel.blaze_named_args),
            kernel.runtime_args.size(),
            kernel.config.index(),
            kernel.config);
    };

    auto hash_cb_format_descriptor = [&](const CBFormatDescriptor& format_descriptor) -> size_t {
        return ttsl::hash::hash_objects_with_default_seed(
            format_descriptor.buffer_index,
            format_descriptor.data_format,
            format_descriptor.page_size,
            format_descriptor.tile,
            format_descriptor.face_geometry);
    };

    auto hash_circular_buffer = [&](const CBDescriptor& cb) -> size_t {
        size_t hash = cb.total_size;
        for (const auto& core_range : cb.core_ranges.ranges()) {
            ttsl::hash::hash_combine(hash, core_range);
        }
        ttsl::hash::hash_combine(hash, cb.format_descriptors.size());
        for (const auto& format_descriptor : cb.format_descriptors) {
            ttsl::hash::hash_combine(hash, hash_cb_format_descriptor(format_descriptor));
        }
        ttsl::hash::hash_combine(hash, cb.remote_format_descriptors.size());
        for (const auto& format_descriptor : cb.remote_format_descriptors) {
            ttsl::hash::hash_combine(hash, hash_cb_format_descriptor(format_descriptor));
        }
        // Whether a buffer backs the CB, not which: it is bound at launch.
        ttsl::hash::hash_combine(
            hash,
            cb.buffer != nullptr || cb.tensor != nullptr || cb.experimental_options.globally_allocated_bound_later);
        // A global CB's buffer and config addresses and its sender/receiver layout are baked into the
        // program, and a cache hit does not re-point them (only tensor-backed CBs are), so key which
        // global CB this is, not just whether there is one.
        ttsl::hash::hash_combine(hash, cb.global_circular_buffer != nullptr);
        if (cb.global_circular_buffer != nullptr) {
            const auto& global_cb = *cb.global_circular_buffer;
            ttsl::hash::hash_combine(
                hash,
                ttsl::hash::hash_objects_with_default_seed(
                    global_cb.buffer_address(), global_cb.config_address(), global_cb.attribute_values()));
        }
        return hash;
    };

    auto hash_semaphore = [&](const SemaphoreDescriptor& semaphore) -> size_t {
        return ttsl::hash::hash_objects_with_default_seed(
            semaphore.core_ranges, semaphore.core_type, semaphore.initial_value);
    };

    size_t hash = 0;
    for (const auto& kernel : program_descriptor.kernels) {
        ttsl::hash::hash_combine(hash, hash_kernel(kernel));
    }
    for (const auto& cb : program_descriptor.cbs) {
        ttsl::hash::hash_combine(hash, hash_circular_buffer(cb));
    }
    for (const auto& semaphore : program_descriptor.semaphores) {
        ttsl::hash::hash_combine(hash, hash_semaphore(semaphore));
    }
    ttsl::hash::hash_combine(hash, tt::tt_metal::internal::hash_reload_table(program_descriptor.reload_table));
    return hash;
}

ttsl::hash::hash_t compute_io_tensors_hash(const std::vector<Tensor>& io_tensors) {
    // Each io tensor's TensorLayout (dtype, page config, memory config, Alignment) and the io count.
    // Metal 2.0 requires an exact layout match on every cache hit, so the key must cover each layout
    // (#59915). Shapes stay out, so one program can serve tensors of different sizes (e.g. sequence
    // lengths) when the descriptor itself does not change.
    size_t hash = io_tensors.size();
    for (const auto& tensor : io_tensors) {
        ttsl::hash::hash_combine(
            hash, ttsl::hash::hash_objects_with_default_seed(tensor.tensor_spec().tensor_layout()));
    }
    return hash;
}

ttsl::hash::hash_t GenericOpDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    size_t hash = 0;
    for (const auto& [mesh_coord_range, program_descriptor] : operation_attributes.mesh_programs) {
        ttsl::hash::hash_combine(hash, mesh_coord_range);
        ttsl::hash::hash_combine(hash, compute_program_descriptor_hash(program_descriptor));
    }
    ttsl::hash::hash_combine(hash, compute_io_tensors_hash(tensor_args.io_tensors));
    return hash;
}

}  // namespace ttnn::operations::generic

namespace ttnn::prim {
namespace {

ttnn::operations::generic::GenericOpDeviceOperation::tensor_args_t make_tensor_args(
    const std::vector<Tensor>& io_tensors) {
    TT_FATAL(
        io_tensors.size() >= 2,
        "io_tensors must contain at least one input tensor and one output tensor, got {} tensors.",
        io_tensors.size());
    return {.io_tensors = io_tensors, .output_tensor = io_tensors.back()};
}

}  // namespace

ttnn::operations::generic::tensor_return_value_t generic_op(
    const std::vector<Tensor>& io_tensors,
    const ttnn::operations::generic::operation_attributes_t& operation_attributes) {
    using OperationType = ttnn::operations::generic::GenericOpDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(operation_attributes, make_tensor_args(io_tensors));
}

void prepare_generic_op(
    const std::vector<Tensor>& io_tensors,
    const ttnn::operations::generic::operation_attributes_t& operation_attributes) {
    using OperationType = ttnn::operations::generic::GenericOpDeviceOperation;
    ttnn::device_operation::prepare<OperationType>(operation_attributes, make_tensor_args(io_tensors));
}

ttnn::device_operation::CompiledProgram compile_generic_op(
    const std::vector<Tensor>& io_tensors,
    const ttnn::operations::generic::operation_attributes_t& operation_attributes) {
    using OperationType = ttnn::operations::generic::GenericOpDeviceOperation;
    return ttnn::device_operation::compile<OperationType>(operation_attributes, make_tensor_args(io_tensors));
}

ttnn::operations::generic::tensor_return_value_t run_compiled_generic_op(
    ttnn::device_operation::CompiledProgram& compiled,
    const std::vector<Tensor>& io_tensors,
    const ttnn::operations::generic::operation_attributes_t& operation_attributes,
    const tt::tt_metal::experimental::KernelConfigBuffer* kernel_config_buffer) {
    using OperationType = ttnn::operations::generic::GenericOpDeviceOperation;
    return ttnn::device_operation::run<OperationType>(
        compiled, operation_attributes, make_tensor_args(io_tensors), kernel_config_buffer);
}
}  // namespace ttnn::prim
