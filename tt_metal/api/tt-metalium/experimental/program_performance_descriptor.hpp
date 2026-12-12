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
// merge_program_descriptors, declare the work of the merged program. A count left at std::nullopt is not declared,
// and is reported as unknown rather than as zero.
struct ProgramPerformanceDescriptor {
    std::optional<std::uint64_t> dram_bytes_read;
    std::optional<std::uint64_t> dram_bytes_written;
    // Matrix-engine (FPU) FLOPs only; SFPU work is not counted
    std::optional<std::uint64_t> flops;
    // std::nullopt: the math fidelity of the program's first compute kernel
    std::optional<MathFidelity> math_fidelity;
};

}  // namespace tt::tt_metal::experimental
