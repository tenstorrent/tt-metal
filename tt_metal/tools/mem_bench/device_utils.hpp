// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <optional>
#include <vector>

#include "context.hpp"

namespace tt::tt_metal::tools::mem_bench {
struct Context;
}  // namespace tt::tt_metal::tools::mem_bench

namespace tt::tt_metal::tools::mem_bench {

std::vector<uint32_t> read_cores(distributed::MeshDevice* device, const CoreRange& cores, uint32_t addr);

// Adds a PCIe bench kernel (and the work unit placing it) to `spec`. Returns the cores it runs on.
std::optional<CoreRange> configure_kernels(
    distributed::MeshDevice* device,
    ProgramSpec& spec,
    const Context& context,
    uint32_t start_y,
    uint32_t num_kernels,
    bool is_writer,
    uint32_t pcie_size,
    uint32_t pcie_offset = 0);

}  // namespace tt::tt_metal::tools::mem_bench
