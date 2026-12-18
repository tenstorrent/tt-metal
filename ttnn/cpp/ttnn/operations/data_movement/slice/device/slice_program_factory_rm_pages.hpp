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

// Returns true if SliceRmPagesProgramFactory can run the slice. That requires runtime_rows, an
// interleaved ROW_MAJOR input of rank 2 to 5, an interleaved output of the input's buffer type, and
// a unit step on the last dim. The other dims may have any bounds and steps. The last dim may be cut
// to a range that starts and ends on the buffer's alignment. Each output page is then an input page
// or an aligned part of one. Examples: the last frames of a [1, T, H, W, C] tensor, the first C / 2
// channels of a frame, and the odd rows and columns of each frame.
bool slice_rm_by_pages(const SliceParams& args, const SliceInputs& tensor_args);

// Copies each output page from its input page (see slice_rm_by_pages). The page map, the offset into
// each page and the page counts are runtime args, and the program always runs on the whole grid. The
// program hash therefore keeps only the row widths, and one program serves every shape and slice.
struct SliceRmPagesProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const SliceParams& args, const SliceInputs& tensor_args, Tensor& output);

    // On a cache hit, updates the page map and the per-core page ranges, and rebinds the tensors.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const SliceParams& args,
        const SliceInputs& tensor_args,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::prim
