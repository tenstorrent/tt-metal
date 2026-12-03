// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/metal_v2_artifacts.hpp"
#include "move_device_operation_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim::qsr {

// Program factory for the MULTI_CORE strategy (Metal 2.0 / MetalV2FactoryConcept): an interleaved move, page by
// page, through a small staging DFB between a reader and a writer kernel. An overlapping move runs on one core
// (MoveOperationAttributes::single_core), walking pages backwards when dst is above src.
struct MoveProgramFactory {
    static constexpr uint32_t num_staging_entries = 2;  // double-buffered, like the legacy copy program's input CB

    // Size of one staging DFB entry: a page, aligned to the stricter of the L1, src and dst alignments.
    static uint32_t staging_entry_size(const Tensor& input, const Tensor& output);

    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const MoveOperationAttributes& operation_attributes,
        const MoveTensorArgs& tensor_args,
        Tensor& tensor_return_value);
};

}  // namespace ttnn::prim::qsr
