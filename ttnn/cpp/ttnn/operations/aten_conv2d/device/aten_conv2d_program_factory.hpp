// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_conv2d_device_operation_types.hpp"

namespace ttnn::operations::aten_conv2d {

// The convolution program (NCHW entry: phases A / B / C). create_descriptor looks the plan up through
// solve_conv_plan (aten_conv2d_planner.hpp, memoized, const&); override_runtime_arguments rewrites the reader's and
// the writer's address common args (common_arg::ADDR_* of kernels/aten_conv2d_args.hpp), nothing else: the key pins
// every other slot.
struct AtenConv2dProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenConv2dParams& attrs, const AtenConv2dInputs& t, Tensor& output);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenConv2dParams& attrs,
        const AtenConv2dInputs& t,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// The NHWC entry's program (aten_conv2d_nhwc: the core alone, on the caller's NHWC TILE tensors). The same kernels
// and the same descriptor builder as the NCHW entry with nchw = 0; override_runtime_arguments rewrites the input,
// weight, bias and output addresses of the reader's and the writer's common args.
struct AtenConv2dNhwcProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenConv2dNhwcParams& attrs, const AtenConv2dNhwcInputs& t, Tensor& output);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenConv2dNhwcParams& attrs,
        const AtenConv2dNhwcInputs& t,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// The weight preparation program (one kernel). Its addresses are prep_common_arg slots.
struct AtenConv2dPrepareWeightProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenConv2dPrepareWeightParams& attrs, const AtenConv2dPrepareWeightInputs& t, Tensor& output);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenConv2dPrepareWeightParams& attrs,
        const AtenConv2dPrepareWeightInputs& t,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_conv2d
