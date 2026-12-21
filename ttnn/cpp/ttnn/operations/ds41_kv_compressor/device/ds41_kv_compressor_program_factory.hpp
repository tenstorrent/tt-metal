// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "ds41_kv_compressor_device_operation_types.hpp"
#include "kernels/ds41_kv_compressor_args.hpp"

namespace ttnn::operations::ds41_kv_compressor {

// Per-unit tile counts for the ratio (the Python's unit_geometry).
struct UnitGeometry {
    uint32_t tiles_in;
    uint32_t x_tiles;
    uint32_t r_tiles;
    uint32_t w_tiles;
    uint32_t rows_per_unit;
};

constexpr UnitGeometry unit_geometry(uint32_t ratio) {
    return ratio == 2 ? UnitGeometry{8, 2, 1, 1, ::ds41_kv_compressor::UNIT_TOKENS / 2}
                      : UnitGeometry{4, 4, 2, 2, ::ds41_kv_compressor::UNIT_TOKENS};
}

// One program per (ratio, rows, math fidelity, tensor specs). create_descriptor plans on a miss: units of
// UNIT_TOKENS tokens split as contiguous ranges over the first cores of the grid (row by row, the first
// num_units % cores get one extra). override_runtime_arguments rewrites the common args only (addresses,
// valid, eps_bits).
struct Ds41KvCompressorProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const Ds41KvCompressorParams& attrs, const Ds41KvCompressorInputs& t, Ds41KvCompressorOutputs& outputs);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const Ds41KvCompressorParams& attrs,
        const Ds41KvCompressorInputs& t,
        Ds41KvCompressorOutputs& outputs,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::ds41_kv_compressor
