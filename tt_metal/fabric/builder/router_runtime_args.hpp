// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The builder's side of the router's runtime args.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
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

// The runtime args of an ERISC with `roles` as words, in the order the router reads them.
inline std::vector<uint32_t> pack_router_runtime_args(
    const RouterRuntimeArgValues& values, const RouterShape& shape, RouterRoles roles = {}) {
    std::vector<uint32_t> words;
    RouterRuntimeArgPacker packer(words);
    walk_router_runtime_args(packer, values, shape, roles);
    return words;
}

// The walk's visitor that reads packed words back into a host struct, in turn, as the router's RuntimeArgReader reads
// them: the reverse of RouterRuntimeArgPacker.
class RouterRuntimeArgUnpacker {
public:
    explicit RouterRuntimeArgUnpacker(std::span<const uint32_t> words) : words_(words) {}

    template <typename Array>
    void array(RouterRuntimeArgLabel label, Array& values, uint32_t count) {
        TT_FATAL(
            count <= values.size(),
            "router runtime arg {} (VC{}): {} values to unpack, storage holds {}",
            static_cast<uint32_t>(label.arg),
            label.vc,
            count,
            values.size());
        for (uint32_t k = 0; k < count; k++) {
            values[k] = take(label);
        }
    }
    template <typename T>
    void word(RouterRuntimeArgLabel label, T& value) {
        value = take(label);
    }

    size_t num_words_read() const { return position_; }

private:
    uint32_t take(RouterRuntimeArgLabel label) {
        TT_FATAL(
            position_ < words_.size(),
            "router runtime arg {} (VC{}) is word {}, but only {} words were packed",
            static_cast<uint32_t>(label.arg),
            label.vc,
            position_,
            words_.size());
        return words_[position_++];
    }

    std::span<const uint32_t> words_;
    size_t position_ = 0;
};

// The runtime args of an ERISC with `roles` read back from `words` with the walk, as the router reads them. Fails
// unless the walk with `shape` and `roles` reads every word and no more.
inline RouterRuntimeArgValues unpack_router_runtime_args(
    std::span<const uint32_t> words, const RouterShape& shape, RouterRoles roles = {}) {
    RouterRuntimeArgValues values{};
    RouterRuntimeArgUnpacker unpacker(words);
    walk_router_runtime_args(unpacker, values, shape, roles);
    TT_FATAL(
        unpacker.num_words_read() == words.size(),
        "{} router runtime arg words were packed, but the walk reads {}",
        words.size(),
        unpacker.num_words_read());
    return values;
}

}  // namespace tt::tt_fabric
