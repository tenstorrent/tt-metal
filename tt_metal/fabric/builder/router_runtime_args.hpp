// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The builder's side of the router's runtime args.

#include <array>
#include <cstdint>
#include <vector>

#include <hostdevcommon/fabric_router_runtime_args.h>
#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/builder/fabric_builder_config.hpp"

namespace tt::tt_fabric {

// Every runtime-arg value of one router, sized to the fabric's maximums: up to num_max_sender_channels sender
// channels, up to num_downstream_edms_2d_vc1_wide downstreams per VC (the widest fanout, 3 mesh directions + Z), and a
// relay block.
using RouterRuntimeArgValues = RouterRuntimeArgStorage<
    builder_config::num_max_sender_channels,
    builder_config::num_downstream_edms_2d_vc1_wide,
    builder_config::num_downstream_edms_2d_vc1_wide,
    builder_config::num_downstream_edms_2d_vc1_wide,
    /*HasRelay=*/true>;
using RouterDownstreamBlockValues = RouterDownstreamBlock<builder_config::num_downstream_edms_2d_vc1_wide>;

// The walk's visitor on the host: appends each value in turn.
class RouterRuntimeArgPacker {
public:
    explicit RouterRuntimeArgPacker(std::vector<uint32_t>& words) : words_(words) {}

    template <typename Array>
    void array(RouterRuntimeArgLabel label, const Array& values, uint32_t count) {
        TT_FATAL(
            count <= values.size(),
            "router runtime arg {} (VC{}): {} values to pack, storage holds {}",
            static_cast<uint32_t>(label.arg),
            label.vc,
            count,
            values.size());
        words_.insert(words_.end(), values.begin(), values.begin() + count);
    }
    template <typename T>
    void word(RouterRuntimeArgLabel /*label*/, const T& value) {
        words_.push_back(static_cast<uint32_t>(value));
    }

private:
    std::vector<uint32_t>& words_;
};

// The router's runtime args as words, in the order the router reads them.
inline std::vector<uint32_t> pack_router_runtime_args(
    const RouterRuntimeArgValues& values, const RouterRuntimeArgCounts& counts) {
    std::vector<uint32_t> words;
    RouterRuntimeArgPacker packer(words);
    walk_router_runtime_args(packer, values, counts);
    return words;
}

}  // namespace tt::tt_fabric
