// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <tt-metalium/data_formats/data_format.hpp>

#include "affine_exclusive_scan_device_operation_types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::experimental::prim {

// Per-core DFBs in AffineExclusiveScanProgramFactory:
// - FP32 tiles: local_a (2*Kt^2), to_remote_a (Kt^2), from_remote_affine (Kt^2 + Kt*Vt), local_b (2*Kt*Vt),
//   to_remote_b (Kt*Vt), initial_state (Kt*Vt), final (Kt*Vt), tail_entry_states (Kt*Vt), reset_b (Kt*Vt),
//   and identity (1) -> 4*Kt^2 + 8*Kt*Vt + 1 FP32 tiles.
// - Summary-dtype tiles: initial_a (Kt^2), initial_b (Kt*Vt), tail_affine (Kt^2 + Kt*Vt) -> 2*Kt^2 + 2*Kt*Vt tiles.
// - Chronology compute channel: 32 bytes.
inline uint64_t affine_exclusive_scan_l1_bytes(
    uint64_t key_tiles, uint64_t value_tiles, tt::DataFormat summary_format) {
    const uint64_t fp32_tiles = (4 * key_tiles * key_tiles) + (8 * key_tiles * value_tiles) + 1;
    const uint64_t summary_tiles = (2 * key_tiles * key_tiles) + (2 * key_tiles * value_tiles);
    return (fp32_tiles * tt::tile_size(tt::DataFormat::Float32)) + (summary_tiles * tt::tile_size(summary_format)) + 32;
}

struct AffineExclusiveScanProgramFactory {
    // One program per tensor range; each device's sp_rank is a per-device run arg, set once at the cache miss.
    static constexpr bool uses_per_device_run_args = true;
    static constexpr bool fixed_per_device_run_args = true;  // sp_rank depends only on the device

    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const AffineExclusiveScanParams&,
        const AffineExclusiveScanInputs&,
        std::vector<Tensor>&,
        const ttnn::MeshCoordinateRangeSet&);
};

}  // namespace ttnn::experimental::prim
