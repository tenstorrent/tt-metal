// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "concat_device_operation_types.hpp"

#include <optional>

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/distributed/types.hpp"

namespace ttnn::prim {

// Returns true if ConcatRowMajorFlatProgramFactory can run the concat. That requires 2 to 16
// interleaved ROW_MAJOR device tensors with the same dtype and buffer type, all dims before the
// concat dim equal to 1, a concat dim other than the last, groups 1, no sub_core_grids, and an
// interleaved output of the inputs' buffer type. The output pages are then the inputs' pages, one
// input after the other. Example: the concat of a [1, T, H, W, C] frame cache and the next frames
// along T.
bool can_use_rm_flat_concat(
    const std::vector<Tensor>& input_tensors,
    uint32_t normalized_dim,
    unsigned int groups,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids);

// Concatenates ROW_MAJOR tensors whose pages, in order, form the output pages (see
// can_use_rm_flat_concat). A reader copies each output page from its input, and the shared writer
// writes them out. The page counts are runtime args, and the program always runs on the whole grid.
// The program hash therefore keeps only the row width, and one program serves every page count.
struct ConcatRowMajorFlatProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const ConcatParams& operation_attributes, const ConcatInputs& tensor_args, Tensor& tensor_return_value);

    // On a cache hit, updates the per-core page ranges and the page counts, and rebinds the
    // tensors.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const ConcatParams& operation_attributes,
        const ConcatInputs& tensor_args,
        Tensor& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::prim
