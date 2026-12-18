// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Regime PLANES of the codegen conv2d: where a PlanesPlan's clusters go
// (planes_cores), the host input's re-layout as the plan's tap planes and its upload into the clusters' L1
// (planes_input_memory_config, planes_upload). The program itself is
// Conv2dCodegenPlanesProgramFactory (conv2d_codegen_program_factory.hpp).

#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_plan.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/types.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

using tt::tt_metal::CoreCoord;

// Cluster (m, n) at index n * g_m + m: the op's placement (each N group on grid rows of its own).
std::vector<CoreCoord> planes_cores(const Plan& plan, const CoreCoord& grid);

// The planes height-sharded in L1, shard n * g_m + m (shard_sticks sticks) on cluster (m, n).
tt::tt_metal::MemoryConfig planes_input_memory_config(const Plan& plan, const CoreCoord& grid);

// The op's own copy of a host input for a PlanesPlan: its tap planes (plane_shards), height-sharded into the L1 of
// the plan's clusters. Shard n * g_m + m holds, plane by plane in (r, b) order, the plane's sticks
// [F_m, F_m + G + Q_r W_out), zeros past its end: F_m is M group m's first output position (32 a tile-row of
// Plan::group_rounds) and G the plan's group_sticks, the most output positions a cluster takes. Plane (r, b) is
// X[i', j] = in[i' s_h - pt + r, j s_w - pl + b] (zero outside the image) for i' < H_out + Q_r, j < W_out,
// Q_r = (kH - 1 - r) / s_h. The caller's tensor is not modified.
Tensor planes_upload(const Tensor& input, const Plan& plan, tt::tt_metal::distributed::MeshDevice* device);

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen
