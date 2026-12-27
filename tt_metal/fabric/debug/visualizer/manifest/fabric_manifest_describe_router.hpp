// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "tt_metal/fabric/fabric_router_builder.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_describe.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_kernel_inputs.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

namespace tt::tt_fabric {

class ComputeMeshRouterBuilder;

// Describes a built router, whole, from what its kernels were fed and from its builders. Call after
// create_kernel, while the builder is alive. Throws when the router was fed a compile-time argument or define that the
// description doesn't read and the unrecorded lists don't name (RouterArgs::fail_on_unclaimed).
manifest::Router describe_router(
    const ComputeMeshRouterBuilder& router,
    const ChipRoutingFacts& chip_facts,
    const manifest::FabricManifestContext& manifest_context);

}  // namespace tt::tt_fabric
