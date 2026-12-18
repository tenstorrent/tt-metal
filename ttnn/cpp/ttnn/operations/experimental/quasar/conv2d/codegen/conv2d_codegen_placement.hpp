// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Where a base plan's clusters, its output shards and a host input's shards go on the grid, and the weight wave's
// per-core arguments (plan_cores, cluster_cores, output_memory_config, host_input_memory_config, shard_local_cores,
// wmc_pad_groups, wmc_runtime_args).

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_plan.hpp"
#include "ttnn/tensor/types.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRangeSet;

// Each N group of a WMC plan with g_n > 1 on grid rows of its own (the compact placement).
bool compact_placement(const Plan& plan, const CoreCoord& grid);

// The shard-local placement of a plan that stages its clusters' bands from the input's L1 shards on the device
// (Plan::band_from_shards, one N group): cluster m on the core of the shard holding most of M group m's band, the
// wave's injector cores kept free where the placement keeps its injectors idle; nullopt where it makes no placement
// (two clusters on one core, or a wave group that does not close into one rectangle). A plan whose shards have the
// native op's height (Geometry::native_out_rows) gets the native op's cores instead, the grid's first ones row by row:
// its output is then the native op's where the clusters pack it. Unless its band outweighs its output
// (Plan::band_outweighs_output): that plan keeps the cores beside its bands and its writers send the output.
std::optional<std::vector<CoreCoord>> shard_local_cores(const Plan& plan);

// The plan's clusters, cluster (m, n) at index n * g_m + m: shard-local, compact or row-major.
std::vector<CoreCoord> plan_cores(const Plan& plan, const CoreCoord& grid);

struct ClusterCores {
    CoreRangeSet core_set;
    std::vector<CoreCoord> cores;
    CoreRangeSet shard_set;
};
ClusterCores cluster_cores(const Plan& plan, const CoreCoord& grid);

// A CoreRangeSet of the cores, one range per row run, in the cores' order.
CoreRangeSet cores_to_set(const std::vector<CoreCoord>& cores);

tt::tt_metal::MemoryConfig output_memory_config(const Plan& plan, const CoreCoord& grid);
tt::tt_metal::MemoryConfig host_input_memory_config(const Plan& plan, const CoreCoord& grid);

// {N group: the idle cores that close the group into its bounding box}.
std::map<i64, std::vector<CoreCoord>> wmc_pad_groups(const Plan& plan, const std::vector<CoreCoord>& cores);

// Per-core values of the wave's runtime arguments, by argument name.
using CoreValues = std::map<std::string, std::map<CoreCoord, std::uint32_t>>;
CoreValues wmc_runtime_args(
    const Plan& plan,
    tt::tt_metal::distributed::MeshDevice& device,
    const std::vector<CoreCoord>& cores,
    i64 grid_x,
    const std::map<i64, std::vector<CoreCoord>>& pads);

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen
