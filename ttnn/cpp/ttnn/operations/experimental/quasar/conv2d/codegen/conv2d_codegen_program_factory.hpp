// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/workload/specification/compute_modes.hpp>

#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_plan.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

// The activation codes the compute kernel knows (its compile-time argument `activation`).
enum class Conv2dCodegenActivation : std::uint32_t { None = 0, Relu = 1 };

struct Conv2dCodegenParams {
    ttnn::operations::experimental::quasar::conv2d_codegen::Plan plan;
    Conv2dCodegenActivation activation = Conv2dCodegenActivation::None;
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi4;
    bool math_approx_mode = true;
    bool fp32_dest_acc_en = false;
};

// The input on the device (the op's own copy of a host input), the prepared weight and bias, and the output, which
// the route allocates before it uploads a host input.
struct Conv2dCodegenInputs {
    Tensor input;
    Tensor weight;
    std::optional<Tensor> bias;
    Tensor output;
};

// The Metal 2.0 program of a base-plan call: the kernels in device/kernels_codegen, with the plan's compile-time
// arguments, defines, runtime arguments, dataflow buffers, scratchpad, semaphores and cores
// (conv2d_codegen_program_factory.cpp).
struct Conv2dCodegenProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
};

// The Metal 2.0 program of a PadPlan call (split PADGRID, with STAIR and the head-first wave): its kernels, arguments,
// buffers, semaphores and cores (conv2d_codegen_padgrid.cpp).
struct Conv2dCodegenPadgridProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
};

// The PadPlan program of a call whose input came in tile layout (Geometry::in_untilize): the same kernels with the row
// pass in front, in which every cluster's NEOs untilize their own shard of the input in place and say so with the
// launch's nonce in the cluster's ready block (an entry behind the band in its ring); the band readers ask a shard's
// cluster before they hand over what they read from it. The nonce is a runtime argument that every launch renews, on a
// cache hit too: a cached program's ready blocks still hold the words of its last launch.
struct Conv2dCodegenPadgridRowPassProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const Conv2dCodegenParams& params,
        const Conv2dCodegenInputs& inputs,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// The Metal 2.0 program of a PlanesPlan call (regime PLANES: the input uploaded as tap planes): its
// kernels, arguments, buffers, semaphores and cores (conv2d_codegen_planes.cpp).
struct Conv2dCodegenPlanesProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
};

// The Metal 2.0 program of a NeoChannelsPlan call (regime NEO_CHANNELS: a cluster's NEOs dealt over the output
// channels, the window unpacked in place from the cluster's band): its kernels, arguments, buffers, semaphores and
// cores (conv2d_codegen_neo_channels.cpp).
struct Conv2dCodegenNeoChannelsProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
};

// The Metal 2.0 program of a KsplitPlan call (regime KSPLIT: the input channels cut across K groups, the partial sums
// sent to their owners and added there): its kernels, arguments, buffers, semaphores and cores
// (conv2d_codegen_ksplit.cpp).
struct Conv2dCodegenKsplitProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const Conv2dCodegenParams& params, const Conv2dCodegenInputs& inputs, Tensor& output);
};

}  // namespace ttnn::prim
