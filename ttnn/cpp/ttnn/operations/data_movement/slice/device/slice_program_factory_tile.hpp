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

// Returns true when a SliceTileProgramFactory program can serve another row
// count. That needs an interleaved TILE input of rank 2 or more, an interleaved
// output, unit steps, bounds given as attributes, no sub_core_grids and no
// preallocated output. Everything that follows the shapes and bounds is then a
// runtime argument, so the program hash leaves the input's rows and the row
// bounds out.
bool slice_tile_program_is_row_free(const SliceParams& args, const SliceInputs& tensor_args);

// Returns true when a row-free slice has at least one output tile per core,
// counting its logical elements / 1024, rounded down, which never exceeds its
// tile count. Its core set is then the whole grid at every row count, and the
// hash leaves the output's rows out too. With fewer tiles the core set follows
// the output's tile count, so the hash keeps the whole output spec.
bool slice_tile_program_fills_grid(const SliceParams& args, const SliceInputs& tensor_args);

struct SliceTileProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const SliceParams& args, const SliceInputs& tensor_args, Tensor& output);

    struct shared_variables_t {
        // Keep the named scalar assignments, not pointers into enqueue/trace runtime storage.
        tt::tt_metal::ProgramRunArgs run_args;
        // The cores the program was built for. A row-free hit recomputes the
        // work split and checks that it lands on the same cores.
        CoreRangeSet all_cores;
    };
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const SliceParams& args, const SliceInputs& tensor_args, Tensor& output);

    static void override_runtime_arguments(
        cached_program_t& cached_program, const SliceParams& args, const SliceInputs& tensor_args, Tensor& output);

    // The most bytes one barrier covers on the batched path; the ring holds two such batches.
    static constexpr uint32_t max_batch_bytes = 32 * 1024;

    // Whether the program runs the batched kernels and not the one-tile ones: only on Quasar, only when the
    // busiest core holds enough tiles, and only when the two-batch ring fits the L1 that is free for program
    // buffers right now. The L1 condition changes with what lives in L1 while the tensor specs stay the same, so
    // the program hash includes the answer. `num_output_tiles` is the tile count of the output's padded shape.
    static bool batches_tiles(const SliceParams& args, const Tensor& input, uint32_t num_output_tiles);
};

}  // namespace ttnn::prim
