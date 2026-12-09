// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_cat_device_operation_types.hpp"

namespace ttnn::operations::aten_cat {

// One factory for every regime (tile_runs / assemble_h / assemble_w): kernels at ::aten_cat::kernel_index.
// create_descriptor plans (plan_aten_cat) and builds reader + writer with common runtime args only.
// override_runtime_arguments rewrites the address slots only: reader common TABLE + stride*k (stride by regime, read
// from the program's arg count / the key-fixed shapes, never re-planned), writer OUT_ADDR and READER_BASE + the same.
struct AtenCatProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenCatParams& attrs, const AtenCatInputs& tensor_args, Tensor& output);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenCatParams& attrs,
        const AtenCatInputs& tensor_args,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_cat
