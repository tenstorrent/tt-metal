// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>

#include <tt_stl/reflection.hpp>

#include "automatmul_device_operation_types.hpp"
#include "automatmul_program_factory.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim::automatmul {

struct AutomatmulDeviceOperation {
    using operation_attributes_t = AutomatmulParams;
    using tensor_args_t = AutomatmulInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t =
        std::variant<
            AutomatmulSpecProgramFactory,
            AutomatmulBandsProgramFactory,
            AutomatmulMeshSpecFactory,
            Automatmul2DProgramFactory,
            AutomatmulRowsProgramFactory,
            AutomatmulGatherProgramFactory,
            Automatmul1DProgramFactory,
            AutomatmulMlpProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    // The planned program's hash, computed once when the LaunchSpec was built: a hit costs one lookup.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::experimental::prim::automatmul

namespace ttnn::prim {
// One planned program into a preallocated output.
Tensor automatmul_launch(
    const Tensor& a,
    const Tensor& w,
    const Tensor& output,
    const ttnn::experimental::prim::automatmul::LaunchSpec& spec,
    const std::vector<Tensor>& outs = {},                 // GCL4 (C8): output chunks 1.. (io_of_chunk(1)..)
    const std::optional<Tensor>& tern_a = std::nullopt,   // GCL5 (C9): the fused addcmul's a / b (io kIoTern / + 1)
    const std::optional<Tensor>& tern_b = std::nullopt);
// Per-die planned programs (one per mesh coordinate range) into a preallocated output.
Tensor automatmul_mesh_launch(
    const Tensor& a,
    const Tensor& w,
    const Tensor& output,
    const ttnn::experimental::prim::automatmul::MeshLaunchSpec& spec,
    const std::vector<Tensor>& outs = {},                 // GCL4 (C8): output chunks 1..
    const std::optional<Tensor>& tern_a = std::nullopt,   // GCL5 (C9): the fused addcmul's a / b (io kIoTern / + 1)
    const std::optional<Tensor>& tern_b = std::nullopt);
// One program built by a C++ factory (BANDS or a 2D chunk) into a preallocated output.
Tensor automatmul_native_launch(
    const Tensor& a,
    const Tensor& w,
    const Tensor& output,
    const ttnn::experimental::prim::automatmul::NativeLaunch& launch,
    const std::optional<Tensor>& w2 = std::nullopt,
    const std::optional<Tensor>& hidden = std::nullopt,
    const std::optional<Tensor>& bias = std::nullopt,
    const std::optional<Tensor>& sparsity = std::nullopt,  // NWT R1: sparse_matmul's mask / index row
    const std::vector<Tensor>& outs = {},                  // GCL4 (C8): output chunks 1.. (io_of_chunk(1)..)
    const std::optional<Tensor>& tern_a = std::nullopt,    // GCL5 (C9): the fused addcmul's a / b (io kIoTern / + 1)
    const std::optional<Tensor>& tern_b = std::nullopt,
    const std::optional<Tensor>& a2 = std::nullopt);       // GCL4: the activation's K suffix (io kIoKspl; epi.kspl)
}  // namespace ttnn::prim
