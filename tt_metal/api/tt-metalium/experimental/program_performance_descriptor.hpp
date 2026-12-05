// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/workload/specification/compute_modes.hpp>

// Experimental and subject to change: this header carries no API-stability guarantee.

namespace tt::tt_metal::experimental {

// Work one program declares for performance reporting, on one device it runs on. Execution ignores it; the op profiler
// reports it so tools can place the program against the DRAM and math roofline. For a program made by
// merge_program_descriptors, declare the work of the merged program.
struct ProgramPerformanceDescriptor {
    std::uint64_t dram_bytes_read = 0;
    std::uint64_t dram_bytes_written = 0;
    std::uint64_t flops = 0;
    // std::nullopt: the math fidelity of the program's first compute kernel
    std::optional<MathFidelity> math_fidelity;
};

}  // namespace tt::tt_metal::experimental
