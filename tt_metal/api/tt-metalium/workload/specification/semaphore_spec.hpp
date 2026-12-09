// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

#include <tt-metalium/experimental/metal2_host_api/advanced_options.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt_stl/strong_type.hpp>

namespace tt::tt_metal {

// ============================================================================
//  SemaphoreSpec API
// ============================================================================
//
// A SemaphoreSpec is a descriptor for a Tenstorrent semaphore,
// which can be used for inter-kernel instance synchronization.
//
// INSTANCING: One semaphore cell per node in the set of target_nodes.
//             (May be backed by a hardware semaphore register or reserved SRAM.)
//
// PLACEMENT: Specified directly via target_nodes. Unlike DFBs, semaphores are
//   remote resources for kernels. Placement cannot be inferred from kernel
//   bindings. With a sub-device manager loaded, target_nodes must stay off
//   other sub-devices' cores. The workload checks this when it is enqueued or
//   added to a command list; ValidateProgramSpec cannot.
//
// BINDING SCOPE: Any DM kernel can bind to any semaphore in the ProgramSpec,
//   regardless of location; any kernel instance can signal any semaphore
//   instance.
//
// ============================================================================

// A name identifying a SemaphoreSpec within a ProgramSpec.
using SemaphoreSpecName = ttsl::StrongType<std::string, struct SemaphoreSpecNameTag>;

struct SemaphoreSpec {
    // Semaphore identifier: used to reference this Semaphore within the ProgramSpec
    SemaphoreSpecName unique_id;

    // Target nodes
    Nodes target_nodes;

    //////////////////////////////////////////////////////////////////////////////
    // Advanced options (see advanced_options.hpp)
    //////////////////////////////////////////////////////////////////////////////
    experimental::SemaphoreAdvancedOptions advanced_options;
};

}  // namespace tt::tt_metal
