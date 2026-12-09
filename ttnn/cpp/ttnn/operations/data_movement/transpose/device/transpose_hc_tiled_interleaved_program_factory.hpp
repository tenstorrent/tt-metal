// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "transpose_device_operation_types.hpp"

#include "ttnn/device_operation.hpp"

#include <tt-metalium/vocabulary/core_coord.hpp>
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::prim {

inline constexpr uint32_t transpose_hc_tiled_block_tiles = 32;
inline constexpr uint32_t transpose_hc_tiled_block_out_entries = 16;
inline constexpr uint32_t transpose_hc_tiled_block_scratch_tiles =
    2 * transpose_hc_tiled_block_tiles + transpose_hc_tiled_block_out_entries;

struct TransposeHCTiledInterleavedProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const TransposeParams& operation_attributes, const TransposeInputs& tensor_args, Tensor& output_tensor);
};

}  // namespace ttnn::prim
