// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "per_core_routed_expert_ffn_types.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

// The experts beside a consumer of their output in the same program (moe_routed_combine_reduce_scatter with experts):
// the experts on the cores [0, grid.x) x [0, grid.y) and, when every expert core has written its last output row,
// one increment of program semaphore `semaphore` on each of `cores` (NoC x | y << 16).
struct ExpertConsumerSignal {
    tt::tt_metal::CoreCoord grid;
    uint32_t semaphore = 0;
    std::vector<uint32_t> cores;
};

// For a program that runs a consumer of the experts' rows beside them (e.g. a fused combine + ring reduce-scatter):
// the experts run on the logical cores [(0, 0), grid - 1] (the work queue's dealer stays at (0, 0)), deal their units in
// group order (expert_dealer.hpp: batches 0 .. batches - 2 one group each, the last batch by the ring reduce-scatter's
// steps), and add 1 to the program semaphore semaphore_id on every consumer core per group whose rows have all landed,
// strictly in group order.
struct PerCoreRoutedExpertFfnGroupSignal {
    tt::tt_metal::CoreCoord grid;
    uint32_t semaphore_id = 0;
    std::vector<tt::tt_metal::CoreCoord> consumer_cores;  // logical
    uint32_t ring_index = 0;
    uint32_t ring_size = 0;
    uint32_t batches = 0;  // e.g. heads: the global experts split into equal ranges
};

// x_tail gathered in the same program while the experts run (moe_experts_all_gather): the units are dealt in `batches`
// (e.g. heads, x's own rows first), and a core reads x_tail rows only once program semaphore `semaphore_id` has
// reached `count` (the gathering's workers each add 1 when done). grid: the expert grid when no group / consumer
// signal sets it.
struct ExpertTailGate {
    tt::tt_metal::CoreCoord grid;
    uint32_t semaphore_id = 0;
    uint32_t count = 0;
    uint32_t batches = 0;
};

struct PerCoreRoutedExpertFfnProgramFactory {
    // One program on the whole compute grid (or group_signal's grid); every buffer address is a common runtime arg
    // bound to its buffer, so a cache hit only patches addresses.
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const PerCoreRoutedExpertFfnParams& operation_attributes,
        const PerCoreRoutedExpertFfnInputs& tensor_args,
        ttnn::Tensor& tensor_return_value,
        const std::optional<PerCoreRoutedExpertFfnGroupSignal>& group_signal = std::nullopt,
        const std::optional<ExpertConsumerSignal>& consumer = std::nullopt,
        const std::optional<ExpertTailGate>& tail_gate = std::nullopt);

    // The same on part of the grid, signalling a consumer once all rows have landed (see ExpertConsumerSignal).
    static tt::tt_metal::ProgramDescriptor create_descriptor_beside(
        const PerCoreRoutedExpertFfnParams& operation_attributes,
        const PerCoreRoutedExpertFfnInputs& tensor_args,
        ttnn::Tensor& tensor_return_value,
        const std::optional<ExpertConsumerSignal>& consumer);

    // L1 bytes free for the circular buffers: from the allocator's base up to the lowest L1 buffer alive now (the
    // model keeps L1 tensors across the call), or the whole L1. The unit size follows it, so it is part of the
    // program hash.
    static uint32_t l1_free_bytes(const PerCoreRoutedExpertFfnInputs& tensor_args);

    // Experimental kernel options, env MOE_EXPERT_OPTS (a bit mask, 0 when unset), read at program creation and part of
    // the program hash. Bit 0: per-core cycle counters (device profiler data, timing study only); the other bits are listed in
    // the program factory.
    static uint32_t experimental_options();
};

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert
