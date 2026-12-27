// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include "roll_device_operation_types.hpp"
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::prim {

// Native single-dim roll for ROW_MAJOR sharded tensors (HEIGHT / WIDTH / BLOCK).
// Implemented as a per-core gather of segment copies over the sharded buffers.
struct RollShardedProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const RollParams& operation_attributes, const RollInputs& tensor_args, Tensor& tensor_return_value);

    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const RollParams& operation_attributes,
        const RollInputs& tensor_args,
        Tensor& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

// The DRAM row-major reader stages sources into 2 scratchpads (`src_base[2]`). Higher-dim rolls whose
// shard band straddles an outer-dim period can need 3+ sources on one dst core — caller must
// route those away (e.g. interleaved round-trip). Pure function of shape / shard / shift / dim.
bool dram_rm_roll_needs_extra_source_shards(const Tensor& input, uint32_t shift, int32_t dim);

// True for tile padding or an overhanging last shard, which the native roll would rotate into real data.
bool sharded_roll_input_has_padding(const Tensor& input);

}  // namespace ttnn::prim
