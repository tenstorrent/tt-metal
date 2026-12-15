// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <hostdevcommon/fabric_router_runtime_args.h>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_kernel_inputs.hpp"

namespace tt::tt_fabric::manifest {

// A runtime argument value and the label the parser gives it, such as "SENDER_CH_3_CONNECTION_SEMAPHORE_ID".
using LabelledWord = std::pair<std::string, uint32_t>;

// ERISC's runtime arguments, labelled by the part of the router each belongs to.
struct LabelledRuntimeArgs {
    // Each value the router reads, by its label. A word that packs one field per downstream edge
    // (VC<v>_DOWNSTREAM_NOC_X and _NOC_Y) gives one value per edge, and the VC's downstream mask none: it says which
    // edge each word is.
    std::vector<LabelledWord> words;
    // The labels in `words` that belong to no part of the router: teardown semaphore slots no edge takes.
    std::vector<std::string> padding;
    // The ERISC's roles (read_erisc_router_roles), which decide which runtime-arg blocks were packed.
    RouterRoles roles;
};

// The label of `arg`'s value for the part at `index`: a sender channel's for the sender arrays, a downstream edge's
// (numbered from 1) on VC `vc` for the downstream block and the teardown semaphores, and unused for the inter-domain
// relay's words. For example DOWNSTREAM_BUFFER_BASE on VC 1 for edge 2 is "VC1_DOWNSTREAM_EDGE_2_BUFFER_BASE".
std::string format_runtime_arg_label(RouterRuntimeArg arg, uint32_t vc, uint32_t index);

// ERISC `erisc`'s router shape, which the kernel walks its runtime arguments by, read from its compile-time args
// through `args` by the reader the kernel uses too (read_router_shape in hostdevcommon/fabric_router_shape.h).
RouterShape read_erisc_router_shape(RouterArgs& args, uint32_t erisc);

// ERISC `erisc`'s roles (router_common.hpp is_sender_role / is_receiver_role), read from IS_SENDER_CHANNEL_<i>_SERVICED
// and IS_RECEIVER_CHANNEL_<i>_SERVICED through `args`.
RouterRoles read_erisc_router_roles(RouterArgs& args, uint32_t erisc, const RouterShape& shape);

// Labels ERISC `erisc`'s runtime arguments by running the walk the kernel reads them with (walk_router_runtime_args in
// hostdevcommon/fabric_router_runtime_args.h), with the kernel's router shape (read_erisc_router_shape) and roles
// (read_erisc_router_roles). Fails when the words run out before the walk ends, or when words are left after it: either
// way the host packed for another router shape or role than the kernel reads, and every word after the disagreement is
// misread.
//
// The kernel indexes a VC's downstream words by dense index, an edge's rank among the set bits of
// VC<v>_DOWNSTREAM_MASK, and its teardown semaphores by that rank after the earlier VCs' downstreams. The parser labels
// each such value by the edge it is instead, so a reader asks for an edge's value by its VC and edge number. It fails
// when a mask's set bits aren't as many as the VC's downstream count, or a packed NoC word has a byte past the VC's
// edges.
LabelledRuntimeArgs parse_runtime_args(RouterArgs& args, uint32_t erisc);

}  // namespace tt::tt_fabric::manifest
