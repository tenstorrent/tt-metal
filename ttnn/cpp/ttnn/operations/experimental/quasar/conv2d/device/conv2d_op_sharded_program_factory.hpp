// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operations/conv/conv2d/device/conv2d_device_operation_types.hpp"

namespace ttnn::prim::qsr {

// Rewrites the legacy SFPU_OP_INIT_ACTIVATION / SFPU_OP_FUNC_ACTIVATION calls that unary::utils::get_defines put in
// `defines` into the 2.0 conv kernel's SFPU_ACTIVATION_OP (the ckernel::op tag), SFPU_ACTIVATION_INIT_ARGS and
// SFPU_ACTIVATION_TILE_ARGS (the same call arguments, tile index first), so the kernel gets the same values.
// `dtype` is the activation's input dtype; an activation with no 2.0 SFPU op is a TT_FATAL.
void to_sfpu_activation_defines(
    const ttnn::operations::unary::UnaryWithParam& activation,
    DataType dtype,
    std::map<std::string, std::string>& defines);

struct Conv2dShardedProgramFactory {
    // Metal 2.0 factory entry point.  Builds the immutable ProgramSpec + mutable
    // ProgramRunArgs (paired in ProgramArtifacts) for the non-width-sharded conv2d
    // (height-sharded, block-sharded without split_reader_cb_shared, and 1D depthwise).
    //
    // The intermediate conv_reader_indices tensor — which must outlive the cached
    // program — is allocated here and parked on ProgramArtifacts::op_owned_tensors
    // (the adapter keeps it alive in the program cache so its device-memory
    // allocation stays at a stable address across dispatches).  This replaces the
    // legacy WorkloadDescriptor::buffers parking.
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dParams& operation_attributes, const Conv2dInputs& tensor_args, Tensor& output_tensor);
};

}  // namespace ttnn::prim::qsr
