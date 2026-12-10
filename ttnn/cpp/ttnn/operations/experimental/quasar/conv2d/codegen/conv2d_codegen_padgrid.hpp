// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Split PADGRID of the codegen conv2d: where a PadPlan's clusters and
// its output's shards go on the grid (padgrid_slots, padgrid_cores, band_placement, holders_of,
// padgrid_output_memory_config), the head-first wave and regime COL decisions, and the compaction's piece table
// (row_pieces). The program itself is Conv2dCodegenPadgridProgramFactory (conv2d_codegen_program_factory.hpp).

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/specification/compute_modes.hpp>

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_placement.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_plan.hpp"
#include "ttnn/tensor/types.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

using tt::tt_metal::CoreCoord;

// The plan's slots, N group n's at [n * g_m, (n + 1) * g_m): the op's placement of its clusters, or the column blocks
// of the grid the N groups fill exactly.
std::vector<CoreCoord> padgrid_slots(const Plan& plan, const CoreCoord& grid);

// The logical cores of the plan's clusters, cluster (m, n) at index n * g_m + m: its N group's slots, dealt to the M
// groups by the bands' staging (band_placement) where the output's shards follow the clusters.
std::vector<CoreCoord> padgrid_cores(const Plan& plan, const CoreCoord& grid);

// The core of each output shard for the plan's clusters at `cores`: a free cluster of the M group that computes most
// of its rows; nullopt where a shard finds none.
std::optional<std::vector<CoreCoord>> holders_of(const Plan& plan, const std::vector<CoreCoord>& cores);

tt::tt_metal::MemoryConfig padgrid_output_memory_config(const Plan& plan, const CoreCoord& grid);

// The most pieces of the compaction a padded tile-row of the plan has (the writer's piece table a tile-row).
i64 row_pieces(const Plan& plan);

// The head-first wave's runtime arguments: its packed words a member.
inline const std::vector<std::string> kHeadWaveArgs = {"wmc_head", "wmc_rc0", "wmc_rc1", "wmc_rc2"};

// Whether the head-first wave's bias injector reads the bias's rows alone: the group's bias, read whole, would be
// delivered after share 0 has been read (the plan's head_rows).
bool head_bias_rows(const Plan& plan);

// The head-first wave's packed words a member, from the wave's per-core values (wmc_runtime_args): wmc_head, its
// share's tiles [begin, end) (bits 0-9, 10-19; share i is head_rows()[i] rows of head_unit() slots), bit 20 its turn on
// DRAM is the first, bit 21 the group's bias injector, bits 22-26 its rank, bit 27 the last injector; wmc_rc<r>,
// rectangle r (six bits each) and its destinations (24-29).
CoreValues head_wave_args(const Plan& plan, const CoreValues& values, bool has_bias);

// Whether the plan's weight wave is the head-first one on the device (its N groups placed as padgrid_slots).
bool padgrid_head_wave(const Plan& plan, tt::tt_metal::distributed::MeshDevice& device);

// What regime COL reads of the call beside the plan: the compute configuration's fidelity and 32-bit accumulation,
// whether there is a bias and whether the input is row-major.
struct ColCall {
    tt::tt_metal::MathFidelity fidelity = tt::tt_metal::MathFidelity::HiFi4;
    bool fp32_dest_acc_en = false;
    bool has_bias = false;
    bool row_major = false;
};

// Whether the plan's clusters run regime COL (col_regime), given the head-first wave decision.
bool col_regime(const Plan& plan, bool head, const ColCall& call);

// The COL wave's two words a cluster (col_root, col_me), or nullopt where an N group is not a whole rectangle of two
// clusters or more, or a coordinate does not fit its bits.
struct ColWave {
    std::map<CoreCoord, std::uint32_t> root, me;
};
std::optional<ColWave> col_wave_args(
    const Plan& plan, tt::tt_metal::distributed::MeshDevice& device, const std::vector<CoreCoord>& cores);

// Whether the program of a PadPlan call runs regime COL on the device: col_regime and a wave it can run.
bool padgrid_col(const Plan& plan, tt::tt_metal::distributed::MeshDevice& device, const ColCall& call);

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen
