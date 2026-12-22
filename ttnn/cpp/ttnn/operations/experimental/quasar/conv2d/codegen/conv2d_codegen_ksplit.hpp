// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Regime KSPLIT of the codegen conv2d: where a KsplitPlan's clusters go
// (ksplit_cores: cluster (m, k) on logical core (m, k)) and where its host input and its output lie (block-sharded in
// L1 over those cores). The program itself is Conv2dCodegenKsplitProgramFactory (conv2d_codegen_program_factory.hpp).

#include <vector>

#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_plan.hpp"
#include "ttnn/tensor/types.hpp"

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

using tt::tt_metal::CoreCoord;

// Cluster (m, k) at logical core (m, k), index k * g_m + m (the op's wave groups: group n is K group k).
std::vector<CoreCoord> ksplit_cores(const Plan& plan);

// The input block-sharded in L1, shard (m, k) on core (m, k): Q row-pairs of sticks x K slice k's channels.
tt::tt_metal::MemoryConfig ksplit_input_memory_config(const Plan& plan);

// The output block-sharded in L1, shard (m, b) on core (m, b), the owner of N block b of M group m.
tt::tt_metal::MemoryConfig ksplit_output_memory_config(const Plan& plan);

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen
