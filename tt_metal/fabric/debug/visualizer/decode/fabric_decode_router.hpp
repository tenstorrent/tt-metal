// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The router stage: one router decoded from its capture in one walk of its regions. Each region is read as its type,
// decoded into a typed DecodedRegion variant, counted in the router's coverage, and checked for findings. Then the
// router's analyses: activity, directions, handshakes, code profiling timers, telemetry statistics, header slots, and
// slot states.

#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <tt_stl/overloaded.hpp>

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_activity.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_capture.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_findings.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_interpret.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_path.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_read.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_router_analysis.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_routing.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_slot_states.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_stream_registers.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_uncredited_at_peer.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

namespace tt::tt_fabric::decode {

// An L1 region's elements, interpreted into DecodedElement values. Single-element L1 regions hold one element.
struct L1Elements {
    std::vector<DecodedElement> elements;
};

// A stream register whose role isn't a count or ERISC sync: its raw word and interpreted value.
struct StreamValue {
    std::optional<uint32_t> raw;
    DecodedElement value;
};

using ReadValue = std::variant<L1Elements, ByteCounts, StreamCount, EriscSync, StreamValue>;

// One read of an active region: where its bytes sit in the .bin, when it was taken, and its decoded value.
struct DecodedRead {
    uint64_t at = 0;
    uint64_t t_ns = 0;
    ReadValue value;
};

// One multi-sample round's read, composing DecodedRead rather than duplicating its fields.
struct DecodedRoundRead {
    uint32_t round = 0;
    DecodedRead read;
};

// An active region: its full read (null if a multi-sampled region missed the full pass) and its rounds (null when the
// region is not multi-sampled).
struct DecodedActive {
    std::optional<DecodedRead> full;
    std::optional<std::vector<DecodedRoundRead>> rounds;
};

struct DecodedInactiveL1 {
    uint64_t at = 0;
    ByteCounts bytes;
};

struct DecodedInactiveReg {
    uint64_t at = 0;
    uint32_t raw = 0;
};

struct DecodedUnread {
    UnreadCode reason{};
};

using DecodedRegion = std::variant<DecodedActive, DecodedInactiveL1, DecodedInactiveReg, DecodedUnread>;

namespace detail {

template <typename T>
ReadValue decode_l1_read_value(const RegionRead<T>& read, const ValueContext& context) {
    if constexpr (has_region_interpreter<T>) {
        return Interpreter<T>::interpret_region(std::span<const T>(read.elements), context);
    } else {
        L1Elements out;
        out.elements.reserve(read.elements.size());
        for (uint32_t index = 0; index < read.elements.size(); ++index) {
            ValueContext element_context = context;
            element_context.element_index = index;
            out.elements.push_back(make_decoded_element(read.elements[index], element_context));
        }
        return out;
    }
}

template <typename T>
ReadValue decode_stream_read_value(
    const RegionRead<T>& read,
    const manifest::content::StreamReg& stream_register,
    const StreamRegisterFacts& register_facts,
    const ValueContext& context) {
    if constexpr (std::is_same_v<T, uint32_t>) {
        const uint32_t value = read.elements.at(0);
        if (const auto* stream_role = std::get_if<StreamRole>(&stream_register.role)) {
            return decode_stream_count(read.word, value, *stream_role, register_facts);
        }
        if (stream_register.role == manifest::StreamRegisterRole(manifest::ScratchRole::MULTI_RISC_TEARDOWN_SYNC)) {
            return decode_erisc_sync(read.word, value);
        }
    }
    return StreamValue{.raw = read.word, .value = make_decoded_element(read.elements.at(0), context)};
}

template <typename T, typename DecodeReadValue>
DecodedActive decode_active_reads(
    const RegionReads<T>& reads, bool multi_sampled, DecodeReadValue&& decode_read_value) {
    DecodedActive out;
    const auto full_read =
        std::ranges::find_if(reads, [](const RegionRead<T>& read) { return !read.round.has_value(); });
    if (full_read != reads.end()) {
        out.full = DecodedRead{
            .at = full_read->bin_offset,
            .t_ns = full_read->t_ns,
            .value = decode_read_value(*full_read),
        };
    }
    if (multi_sampled) {
        std::vector<DecodedRoundRead> rounds;
        for (const RegionRead<T>& read : reads) {
            if (!read.round.has_value()) {
                continue;
            }
            rounds.push_back(DecodedRoundRead{
                .round = *read.round,
                .read = DecodedRead{.at = read.bin_offset, .t_ns = read.t_ns, .value = decode_read_value(read)},
            });
        }
        out.rounds = std::move(rounds);
    }
    return out;
}

inline DecodedRegion decode_inactive_region(const InactiveRegion& inactive) {
    return std::visit(
        ttsl::overloaded{
            [](const InactiveL1& l1) -> DecodedRegion {
                return DecodedInactiveL1{.at = l1.bin_offset, .bytes = count_bytes(l1.bytes)};
            },
            [](const InactiveRegister& reg) -> DecodedRegion {
                return DecodedInactiveReg{.at = reg.bin_offset, .raw = reg.word};
            },
        },
        inactive);
}

template <typename T, typename DecodeReadValue>
DecodedRegion decode_region_values(
    const RegionValues<T>& values, bool multi_sampled, DecodeReadValue&& decode_read_value) {
    return std::visit(
        ttsl::overloaded{
            [&](const RegionReads<T>& reads) -> DecodedRegion {
                return decode_active_reads(reads, multi_sampled, decode_read_value);
            },
            [](const InactiveRegion& inactive) -> DecodedRegion { return decode_inactive_region(inactive); },
            [](const Unread& unread) -> DecodedRegion { return DecodedUnread{.reason = unread.code}; },
        },
        values);
}

}  // namespace detail

template <typename T>
DecodedRegion decode_l1_region(
    const RegionValues<T>& values, const manifest::content::L1& region, const ValueContext& context) {
    return detail::decode_region_values(values, region.multi_sampled.has_value(), [&](const RegionRead<T>& read) {
        return detail::decode_l1_read_value(read, context);
    });
}

template <typename T>
DecodedRegion decode_stream_region(
    const RegionValues<T>& values,
    const manifest::content::StreamReg& stream_register,
    const StreamRegisterFacts& register_facts,
    const ValueContext& context) {
    return detail::decode_region_values(
        values, stream_register.multi_sampled.has_value(), [&](const RegionRead<T>& read) {
            return detail::decode_stream_read_value(read, stream_register, register_facts, context);
        });
}

// The router's analysis: what decode concludes about the router as a whole.
struct RouterAnalysis {
    CaptureCoverage capture;
    // Null when capture read nothing of the router. A router whose full read failed has one from its rounds.
    std::optional<RouterActivityVerdict> activity;
    // Null in 1D.
    std::optional<std::vector<VcDirections>> directions;
    // Which of its chip's routing table copies holds the router's table, from the rank's routing analysis. Null when
    // the router has no full read of its table.
    std::optional<RouterRoutingTable> routing_table;
};

// A sender channel's analysis.
struct SenderChannelAnalysis {
    // From the channel progress log. Null when the router was built with the log off, or the channel has no slots or
    // no ERISC with a log runs it.
    std::optional<SenderSlots> slots;
    // From the rank's uncredited at peer analysis. Null where the channel isn't fed by a sibling of this rank, or it
    // has none.
    std::optional<UncreditedAtPeer> uncredited_at_peer;
};

// A receiver channel's analysis.
struct ReceiverChannelAnalysis {
    // From the channel progress log. Null when the router was built with the log off, or the channel has no slots or
    // no ERISC with a log runs it.
    std::optional<ReceiverSlots> slots;
};

// Everything decode produces for one router, written under decoded.routers[<path>].
struct DecodedRouterData {
    // Keyed by for_each_router_region path, e.g. "fields/erisc0/edm_status".
    std::map<std::string, DecodedRegion> regions;
    // Keyed by for_each_arch_area name, e.g. "heartbeat".
    std::map<std::string, DecodedRegion> arch_areas;
    // decode_router fills all but routing_table, which decode_rank fills once the rank's routing analysis has run.
    RouterAnalysis analysis;
    // Indexed [vc][channel], matching manifest::RouterChannels::senders. decode_rank fills uncredited_at_peer.
    std::vector<std::vector<SenderChannelAnalysis>> sender_channel_analyses;
    // Indexed [vc][channel], matching manifest::RouterChannels::receivers.
    std::vector<std::vector<ReceiverChannelAnalysis>> receiver_channel_analyses;
    // Each ERISC's handshake whose region capture read in full.
    std::vector<EriscHandshake> handshakes;
    // Each ERISC's code profiling timers that are on, where it has a code_profiling region.
    std::vector<EriscCodeProfilingTimers> code_profiling_timers;
    // Which telemetry statistics the router's ERISCs write.
    TelemetryAnalysis telemetry;
    // Each ring buffer's slots that capture read in full, keyed by ring-buffer region path: whether each was written,
    // and its packet's path.
    std::map<std::string, HeaderSlotsAnalysis> header_slots;
};

// One router, decoded: only its own results. What needs other routers too is the rank's (DecodedRank).
struct DecodedRouter {
    manifest::RouterRef ref;
    // Such as "M0/C7/E0".
    std::string path;
    // The router's manifest entry, in the facts the rank was decoded from.
    const manifest::Router* router = nullptr;
    DecodedRouterData data;
    // What decode found about the router: what capture recorded, then its regions', then its directions' and its slot
    // states'. decode_rank moves them into the rank's findings.
    std::vector<Finding> findings;
};

// Decodes one router from its capture: every region's and arch area's DecodedRegion, its coverage, its analyses, and
// its findings. `rank` is the rank the capture's router is from.
DecodedRouter decode_router(const RouterCapture& capture, const RankContext& rank);

}  // namespace tt::tt_fabric::decode
