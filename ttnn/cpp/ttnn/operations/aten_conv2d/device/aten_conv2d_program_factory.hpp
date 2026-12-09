// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_conv2d_device_operation_types.hpp"

namespace ttnn::operations::aten_conv2d {

// The conv program (reader, writer, compute; kernels/aten_conv2d_args.hpp kernel_index): phases A / B / C of the NCHW
// entry in one program. create_descriptor solves the plan (planner.hpp, memoized) and builds everything once;
// override_runtime_arguments writes only the six buffer addresses (reader / writer common args) on a hit. Every other
// value (the work split, core count, barrier core) is fixed by the default key (attributes + tensor specs).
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

// The weight preparation program (one data-movement kernel, kernels/aten_conv2d_prepare_weight.cpp).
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
