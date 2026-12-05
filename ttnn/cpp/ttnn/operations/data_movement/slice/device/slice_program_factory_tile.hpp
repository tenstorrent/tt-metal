// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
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

struct SliceTileProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const SliceParams& args, const SliceInputs& tensor_args, Tensor& output);

    struct shared_variables_t {
        // Keep the named scalar assignments, not pointers into enqueue/trace runtime storage.
        tt::tt_metal::ProgramRunArgs run_args;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const SliceParams& args, const SliceInputs& tensor_args, Tensor& output);

    static void override_runtime_arguments(
        cached_program_t& cached_program, const SliceParams& args, const SliceInputs& tensor_args, Tensor& output);

    // The most bytes one barrier covers on the batched path; the ring holds two such batches.
    static constexpr uint32_t max_batch_bytes = 32 * 1024;

    // Whether the two-batch ring fits the L1 that is free for program buffers right now. On Quasar the answer
    // picks between the batched and the one-tile kernels, and it changes with what lives in L1 while the tensor
    // specs stay the same, so the program hash includes it.
    static bool batch_ring_fits_l1(const Tensor& input);
};

}  // namespace ttnn::prim
