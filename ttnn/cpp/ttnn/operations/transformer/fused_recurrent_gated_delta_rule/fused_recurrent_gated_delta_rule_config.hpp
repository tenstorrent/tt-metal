// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Program geometry of fused_recurrent_gated_delta_rule: how the (batch row, value head) work is cut into units and
// placed on the grid. The unit map is device/kernels/fused_recurrent_gdn_units.hpp.

#pragma once

#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>

namespace ttnn::transformer {

struct FusedRecurrentGdnProgramConfig {
    // NV: V-slices per head, 1, 2 or 4 (V / 32 / NV tile columns per unit). nullopt = the op's pick.
    std::optional<uint32_t> num_slices;
    // The most units (b, hv, V-slice) a core runs. nullopt = balanced to within one across the grid.
    std::optional<uint32_t> units_per_core;
};

// The geometry of one call, as the op resolves it from the shapes, the grid and the program config.
struct FusedRecurrentGdnGeometry {
    uint32_t num_slices;      // NV
    uint32_t units_per_core;  // the most units a core runs
    uint32_t num_cores;       // C: the cores 0 .. C - 1; core c is at (c / grid_y, c % grid_y)
    uint32_t num_units;       // N = B * HV * NV
    uint32_t grid_y;
    uint32_t num_value_heads;  // HV
    // The cost model's estimate of the program's device time, in ns (a P100, fp32 inputs, the state in DRAM).
    uint64_t predicted_time_ns;

    // The units core c runs: {first, count}.
    std::pair<uint32_t, uint32_t> core_units(uint32_t c) const;
    // Unit u as {b, hv, s}: batch row, value head, V-slice.
    std::tuple<uint32_t, uint32_t, uint32_t> unit(uint32_t u) const;
};

// Resolves the geometry and checks the program config, each rule on its own message. A field the config leaves out is
// the op's pick: the slices per head with the lowest estimated time at one token among those whose buffers fit
// `l1_bytes` (a core's L1 for CBs; nullopt: not checked), the units spread over the grid. The buffers are counted as
// the largest the call can take (a bf16 input and output, the ring). The grid comes at CoreCoord's width, so its check
// sees the whole value.
FusedRecurrentGdnGeometry resolve_fused_recurrent_gdn_geometry(
    uint32_t batch_size,
    uint32_t num_value_heads,
    uint32_t key_dim,
    uint32_t value_dim,
    uint32_t num_tokens,
    uint64_t grid_x,
    uint64_t grid_y,
    const std::optional<FusedRecurrentGdnProgramConfig>& program_config = std::nullopt,
    std::optional<uint64_t> l1_bytes = std::nullopt);

// The per-token CBs and the ring layout are sized for at most this many tokens in one call.
inline constexpr uint32_t kFusedRecurrentGdnMaxTokensPerCall = 32;

}  // namespace ttnn::transformer
