// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_batch_norm_device_operation_types.hpp"

namespace ttnn::operations::aten_batch_norm {

// Kernel order in every descriptor (kernels/aten_batch_norm_args.hpp kernel_index): READER, WRITER, COMPUTE.
//
// Both factories: create_descriptor plans (aten_batch_norm_planner.hpp) on a miss; override_runtime_arguments on a
// hit writes only common args, each only when its value changed: the tensor addresses (reader: x and the four
// parameters; writer: out, save_mean, save_invstd and, in training, the running stats) and the per-call scalars
// (eps_bits; train: momentum_bits). Everything else (work split, n_count, unbias) is pinned by the key.

// training == false: regimes eval_outer_stream / eval_outer_param_mcast / eval_rowcol (+ rowcol multicast).
struct AtenBatchNormEvalProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenBatchNormParams& attrs, const AtenBatchNormInputs& t, std::vector<Tensor>& outputs);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenBatchNormParams& attrs,
        const AtenBatchNormInputs& t,
        std::vector<Tensor>& outputs,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// training == true: train_outer_resident / train_outer_stream / train_split_combine / train_rowcol.
struct AtenBatchNormTrainProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenBatchNormParams& attrs, const AtenBatchNormInputs& t, std::vector<Tensor>& outputs);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenBatchNormParams& attrs,
        const AtenBatchNormInputs& t,
        std::vector<Tensor>& outputs,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_batch_norm
