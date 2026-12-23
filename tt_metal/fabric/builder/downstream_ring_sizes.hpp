// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

#include <tt_stl/assert.hpp>

#include "tt_metal/fabric/builder/fabric_builder_config.hpp"
#include "tt_metal/hostdevcommon/api/hostdevcommon/fabric_common.h"

namespace tt::tt_fabric {

// The ring size of the downstream sender channel each of a router's downstream entries forwards into, per VC: that
// channel's slots on the downstream router (router_downstream.hpp, DownstreamTraits::num_slots). An entry with no
// downstream holds no ring size, which is distinct from any recorded one.
class DownstreamRingSizes {
public:
    static constexpr std::size_t num_vcs = builder_config::num_max_receiver_channels;
    static constexpr std::size_t num_entries = builder_config::num_downstream_edms_2d_vc1_wide;

    // Records the ring size of the sender channel that `entry` of `vc` forwards into. A ring has at least one slot,
    // and an entry forwards into one ring size.
    void record(std::uint32_t vc, std::size_t entry, std::size_t num_buffers) {
        TT_FATAL(num_buffers != 0, "VC{} downstream entry {} is connected to a sender channel of 0 buffers", vc, entry);
        std::optional<std::size_t>& ring = by_entry_.at(vc).at(entry);
        TT_FATAL(
            !ring.has_value() || *ring == num_buffers,
            "VC{} downstream entry {} is connected to sender channels of {} and {} buffers",
            vc,
            entry,
            *ring,
            num_buffers);
        ring = num_buffers;
    }

    // DOWNSTREAM_VC<vc>_SENDER_NUM_BUFFERS: one field per entry, entry 0 lowest. An entry with no downstream is never
    // forwarded to; it holds the VC's largest ring, so a VC whose rings have one size emits it in every field. A VC
    // with no downstream emits 0.
    std::uint32_t packed(std::uint32_t vc) const {
        static_assert(num_entries * downstream_sender_num_buffers_bits <= 32, "a VC's ring sizes must fit in one word");
        const auto& by_entry = by_entry_.at(vc);
        std::size_t largest = 0;
        for (const auto& ring : by_entry) {
            if (ring.has_value() && *ring > largest) {
                largest = *ring;
            }
        }
        std::uint32_t packed = 0;
        for (std::size_t entry = 0; entry < num_entries; entry++) {
            const std::size_t num_buffers = by_entry[entry].value_or(largest);
            TT_FATAL(
                num_buffers < (std::size_t{1} << downstream_sender_num_buffers_bits),
                "VC{} downstream entry {} has {} buffers, more than a {}-bit field holds",
                vc,
                entry,
                num_buffers,
                downstream_sender_num_buffers_bits);
            packed |= static_cast<std::uint32_t>(num_buffers) << (entry * downstream_sender_num_buffers_bits);
        }
        return packed;
    }

    // The ring size recorded for `entry` of `vc` (none: no downstream)
    std::optional<std::size_t> at(std::uint32_t vc, std::size_t entry) const { return by_entry_.at(vc).at(entry); }

private:
    std::array<std::array<std::optional<std::size_t>, num_entries>, num_vcs> by_entry_ = {};
};

}  // namespace tt::tt_fabric
