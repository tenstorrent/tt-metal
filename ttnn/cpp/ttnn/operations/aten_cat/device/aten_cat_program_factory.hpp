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
// create_descriptor solves the plan (solve_aten_cat), builds the core set and reader + writer with common runtime args
// only. override_runtime_arguments reads the call's memoized plan (the one the cache key solved) and brings every
// common slot the key leaves out (sizes along dim, the split's page counts, the per-input table, every address) to
// this call's value: reader [0, n), writer OUT_ADDR and READER_BASE + the same, each written only when it differs from
// what the program holds.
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
