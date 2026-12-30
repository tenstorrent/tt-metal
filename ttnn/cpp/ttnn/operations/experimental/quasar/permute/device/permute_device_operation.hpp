// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <variant>

#include <tt_stl/small_vector.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/experimental/quasar/permute/device/permute_plan.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim::qsr {

// Quasar leaves six DM harts of a cluster to kernels (DM0 serves the DFB ISR, DM1 the remapper).
constexpr uint32_t kPermuteMaxThreads = 6;
// Largest L1 window (read or write) of one DM thread; a thread owns one of each. 128 KiB is 32 fp32 tiles: the
// run a TILE permute gathers when a tile axis leaves the tile, so that case moves a whole tile row or column
// per block. permute() lowers the cap (PermuteParams::max_window_bytes) when a cluster's free L1 does not hold all
// the threads' windows.
constexpr uint32_t kPermuteMaxWindowBytes = 128 * 1024;

struct PermuteParams {
    ttsl::SmallVector<uint32_t> dims;
    tt::tt_metal::MemoryConfig output_mem_config;
    float pad_value = 0.0f;
    uint32_t num_threads = kPermuteMaxThreads;
    // Cap on one DM thread's read or write window. It fixes the block plan, which is baked into the program
    // (scratchpad size, the plan words), so it is an attribute and with that part of the program cache key: the
    // factory derives nothing from the L1 that happens to be free when it runs. permute() picks it.
    uint32_t max_window_bytes = kPermuteMaxWindowBytes;
};

struct PermuteInputs {
    Tensor input;
};

// The block plan of one permute: how the tensor is cut into blocks and how a DM thread moves one block.
permute_plan::BlockPlan permute_block_plan(
    const PermuteParams& params,
    const Tensor& input,
    uint32_t target_blocks,
    uint32_t max_window_bytes = kPermuteMaxWindowBytes);

// Blocks the plan aims for: enough for every DM thread of every cluster to hold two.
uint32_t permute_target_blocks(const Tensor& input, uint32_t num_threads);

// L1 bytes of a cluster that the scratchpad (all threads' windows) of a program built now may take: what is free
// below the lowest allocation, less a margin for what the program itself allocates.
uint64_t permute_l1_budget_bytes(const Tensor& input);

// L1 bytes all the DM threads' windows of a plan take in one cluster.
uint64_t permute_scratchpad_bytes(const permute_plan::BlockPlan& plan, uint32_t num_threads);

// The largest window cap, kPermuteMaxWindowBytes halved as often as needed, whose plan fits `l1_budget_bytes`. When
// even the smallest block of the permutation does not fit, the cap of that smallest block: the factory reports it.
uint32_t permute_fit_window_bytes(const PermuteParams& params, const Tensor& input, uint64_t l1_budget_bytes);

struct PermuteProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const PermuteParams& operation_attributes, const PermuteInputs& tensor_args, Tensor& tensor_return_value);
};

struct PermuteDeviceOperation {
    using operation_attributes_t = PermuteParams;
    using tensor_args_t = PermuteInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<PermuteProgramFactory>;

    static program_factory_t select_program_factory(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static void validate_on_program_cache_miss(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);
};

Tensor permute(
    const Tensor& input_tensor,
    const ttsl::SmallVector<uint32_t>& dims,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    float pad_value = 0.0f,
    uint32_t num_threads = kPermuteMaxThreads);

}  // namespace ttnn::prim::qsr
