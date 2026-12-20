// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <tuple>

#include <tt_stl/reflection.hpp>

#include "sparse_dispatch_2d_plan.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d {

// The mesh wiring and port cores one cached program is built for (from MoEBlockResources; computed once, shared).
struct SparseDispatch2dPorts {
    MeshPlan plan;
    PortCores cores;
};

struct SparseDispatch2dParams {
    // Structural, hashed. plan_key: MoEBlockResources::plan_key() (config, dims, mesh shape, wrap, fabric config, max
    // payload): it determines `ports`.
    ttsl::hash::hash_t plan_key = 0;
    uint32_t group = kGroups.back();  // L1 ceiling for a reader -> sender hand-off
    uint32_t row_offset = 0;          // First local row processed by this launch.
    // Derived from the hashed fields above; not hashed itself.
    std::shared_ptr<const SparseDispatch2dPorts> ports;

    // (reflection / logging: the structural fields; `ports` follows from them)
    static constexpr auto attribute_names = std::forward_as_tuple("plan_key", "group", "row_offset");
    auto attribute_values() const { return std::forward_as_tuple(plan_key, group, row_offset); }
};

struct SparseDispatch2dInputs {
    Tensor xbuf;   // [1, 1, S, W] local BF16 rows from the head
    Tensor route;  // [1, 1, 1, RW * S] uint32 ROW_MAJOR, DRAM interleaved: the own rows' route words
    // The port cores' semaphore words (MoEBlockResources persistent words "sparse_dispatch_2d/ports/sems"): per port
    // core the three ring counters and the fence's ready word, 16 B apart. Persistent and zero between calls.
    Tensor sems;
    Tensor packed;  // [1, 1, N * S, packed_words] DRAM pages, one per global token
    // One L1 address across all worker cores and chips. Each port places its manifest at the
    // arena base, followed by rows, metadata, plan, stage and arguments at DRAM-aligned offsets.
    Tensor arena;
};

}  // namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d
