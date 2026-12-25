// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_fields.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_kernel_inputs.hpp"

namespace tt::tt_fabric::manifest {

// The FieldIndex of every part of the router that indexed arguments are fed for. describe_router makes them once,
// reads each part's arguments at its FieldIndex, and passes them to claim_router_padding.
struct RouterFieldIndices {
    // One per VC the router has, with only `vc` set: the parts a per-VC argument (FieldsOwner::VC) is read for.
    std::vector<FieldIndex> vcs;
    std::vector<FieldIndex> senders;
    std::vector<FieldIndex> receivers;
    std::vector<FieldIndex> edges;
};

// Claims the arguments the builder feeds for parts the router doesn't have: the source tables' indexed arguments and
// the indexed arguments describe_router reads itself. The builder feeds each at every index up to a fixed count (for
// channels, the fabric's maximum sender or receiver count); the kernel sizes its tables by that count but never runs
// the entries past the router's own, so the manifest records nothing for them.
//
// An argument at a part in `indices` is the router's own and is left for describe_router to read. One fed past the
// fixed count is left unclaimed too, and RouterArgs::fail_on_unclaimed reports it.
void claim_router_padding(RouterArgs& args, const RouterFieldIndices& indices);

}  // namespace tt::tt_fabric::manifest
