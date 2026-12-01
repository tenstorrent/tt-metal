// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// ttnn.experimental.moe_block.sparse_dispatch_2d: the sparse 2D dispatch of the routed rows (multi-hop unicast trees
// over the port cores). See README.md.

#pragma once

#include <cstdint>
#include <optional>

#include "ttnn/operations/experimental/moe_block/common/moe_block_resources.hpp"
#include "ttnn/operations/experimental/moe_block/flat_routed_expert/device/flat_routed_expert_device_operation_types.hpp"
#include "ttnn/operations/experimental/moe_block/flat_routed_expert/device/flat_routed_expert_plan.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d {

// Every chip's own S rows sit at slots (r * C + c) * S + t of xbuf ([1, 1, N * S, W] ROW_MAJOR, DRAM interleaved);
// route ([1, 1, 1, RW * S] uint32) holds their route words. Each row lands in the same slot of every chip its route
// word names; xbuf is returned (filled in place). Rows a reader -> sender hand-off: dispatch_group(resources); rows a
// fabric packet: 2 when two rows fit the payload; manifest entries a stream batch: 16.
// The row group the dispatch takes by default: the block's L1 plan's (BlockL1Plan.dispatch_group), else the largest
// supported (kGroups).
uint32_t dispatch_group(const MoEBlockResources& resources);

// The dispatch's own port cores (logical, (x << 8) | y, sorted; every chip's, merged): what a preload in the dispatch
// leaves out (FlatLayoutOptions::preload_skip) so the ports keep their cores. Empty with
// SPARSE_DISPATCH_PRELOAD_OFF_FLAT set: the ports then move to the cores the flat plan leaves free and every flat core
// is preloaded.
std::vector<uint32_t> preload_skip_cores(MoEBlockResources& resources);

// arena: the block's L1 arena of the call; the CBs go in its first CbSizes::arena_bytes() on every port core
// (device/sparse_dispatch_2d_plan.hpp) instead of being static CBs. Absent: static CBs.
Tensor sparse_dispatch_2d(
    const Tensor& xbuf,
    const Tensor& route,
    MoEBlockResources& resources,
    const std::optional<Tensor>& arena = std::nullopt);

// sparse_dispatch_2d with the flat routed expert's preload in the same program: `preload_config` a
// FlatLayoutOptions.preload_only config of the experts the block runs next (its plan `preload_plan`), `preload` their
// tensors (arena: `arena`, required). The ports keep their cores when the config skips them (preload_skip_cores), else
// they go on the cores the flat plan leaves free.
Tensor sparse_dispatch_2d_with_preload(
    const Tensor& xbuf,
    const Tensor& route,
    MoEBlockResources& resources,
    const Tensor& arena,
    const flat_routed_expert::FlatRoutedExpertConfig& preload_config,
    const std::shared_ptr<const flat_routed_expert::FlatRoutedExpertPlan>& preload_plan,
    const flat_routed_expert::FlatRoutedExpertInputs& preload);

}  // namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d
