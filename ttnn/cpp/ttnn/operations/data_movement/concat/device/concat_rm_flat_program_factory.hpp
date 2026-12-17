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

// Returns true when ConcatRowMajorFlatProgramFactory can run the concat. That needs 2 to 16
// interleaved ROW_MAJOR device tensors of one dtype and buffer type, whose dims before the concat
// dim are all 1, concatenated along a dim other than the last, with groups 1, no sub_core_grids and
// an interleaved output of the inputs' buffer type. The output pages are then the inputs' pages,
// one input after the other: the concat of a [1, T, H, W, C] frame cache and the next frames along
// T is one.
bool can_use_rm_flat_concat(
    const std::vector<Tensor>& input_tensors,
    uint32_t normalized_dim,
    unsigned int groups,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids);

// This factory concatenates ROW_MAJOR tensors whose output pages are their pages in order (see
// can_use_rm_flat_concat). A reader copies each output page from its input, and the shared writer
// drains them. The page counts are runtime arguments, and the cores are the whole grid at every
// count, so the program hash keeps only the row width and one program serves every page count.
struct ConcatRowMajorFlatProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const ConcatParams& operation_attributes, const ConcatInputs& tensor_args, Tensor& tensor_return_value);

    // Rewrites the per-core page ranges and the page counts, and rebinds the tensors.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const ConcatParams& operation_attributes,
        const ConcatInputs& tensor_args,
        Tensor& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::prim
