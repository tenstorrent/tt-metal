// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <optional>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include "ttnn/distributed/types.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operations/data_movement/slice/device/slice_device_operation_types.hpp"

namespace ttnn::prim {

// Returns true when SliceRmPagesProgramFactory can run the slice: runtime_rows on an interleaved
// ROW_MAJOR input of rank 2 to 5, into an interleaved output of the input's buffer type, with any
// bounds and steps on the dims but the last, and a unit step on the last. The last dim may be cut to
// a range that starts and ends on the buffer's alignment. Each output page is then an input page,
// or an aligned part of one: the last frames of a [1, T, H, W, C] tensor, the first C / 2 channels
// of one of its frames, and its odd rows and columns are all such slices.
bool slice_rm_by_pages(const SliceParams& args, const SliceInputs& tensor_args);

// This factory copies each output page from its input page (see slice_rm_by_pages). The page map,
// the offset into each page and the page counts are runtime arguments, and the cores are the whole
// grid at every count, so the program hash keeps only the row widths and one program serves every
// shape and slice of them.
struct SliceRmPagesProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const SliceParams& args, const SliceInputs& tensor_args, Tensor& output);

    // Rewrites the per-core page ranges and rebinds the tensors.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const SliceParams& args,
        const SliceInputs& tensor_args,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::prim
