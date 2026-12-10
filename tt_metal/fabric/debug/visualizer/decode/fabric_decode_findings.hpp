// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Findings: what decode reports about a rank beside its values, each with a code from a closed set. A finding never
// aborts decode; it's written in the decoded file's decoded.findings.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_capture.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_interpret.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_router_analysis.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_stream_registers.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_read.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

namespace tt::tt_fabric::decode {

// What a finding is about. Written by lower_enum_name.
enum class FindingCode : uint8_t {
    // -- What capture recorded. --

    // Capture read nothing of the router: no record entry, its chip missing or another architecture, or its core not
    // found. One per router.
    ROUTER_NOT_READ,
    // The full read's L1 read failed. One per router, not one per region.
    L1_READ_FAILED,
    // A register read of the full read failed, so the L1 and the registers after it weren't read. One per router.
    REGISTER_READ_FAILED,
    // A round's read failed, so the router's later rounds weren't read. Its full read still was.
    ROUND_READ_FAILED,
    // Capture read the manifest's core, though the reader puts the router's channel on another.
    CORE_MISMATCH,
    // The record has a router the manifest doesn't.
    ROUTER_NOT_IN_MANIFEST,

    // -- What decode found. --

    // The manifest names a stream register capture didn't read.
    REGISTER_NOT_CAPTURED,
    // A region isn't inside the L1 capture read.
    OUTSIDE_CAPTURED_L1,
    // A region's elements are smaller than its type, so its layout isn't this build's.
    TYPE_LARGER_THAN_ELEMENT,
    // An enum region holds a value that names no enumerator.
    UNKNOWN_ENUMERATOR,
    // A stream register's count, as the router reads it, is above its channel's slots: taken below zero, or given
    // more than the channel holds.
    STREAM_COUNT_OUT_OF_RANGE,
    // A sender channel's uncredited_at_peer is negative: its free slots and its producer's edge were read while the
    // routers moved.
    UNCREDITED_AT_PEER_NEGATIVE,
    // A channel's slot states, from the channel progress log and its count register, came to more slots than it has:
    // on a router that's moving, the two were read apart; on a stopped one, the router's own counts disagree.
    SLOT_COUNTS_OVER_DEPTH,
    // The channel progress log's next slot for a channel isn't a slot of its ring buffer.
    PROGRESS_LOG_NEXT_SLOT_OUTSIDE_RING,
    // A VC is connected to a sibling it never forwards to: expected on an E/W router that can't turn.
    CONNECTED_NOT_LIVE,
    // A VC forwards to a direction it has no sibling for: expected on a corner chip, since a correct
    // route never asks for it; a packet routed there blocks.
    LIVE_NOT_CONNECTED,
    // A chip's routers hold routing tables that differ beyond state_manager, the router's own. One per chip.
    ROUTING_TABLE_COPIES_DIFFER,
    // A routing table's mesh id, device id or, in 2D, coordinates aren't the manifest chip's. One per group of routers
    // with the same table.
    ROUTING_TABLE_IDENTITY_MISMATCH,
    // A 2D routing table's mesh shape isn't the manifest mesh's.
    ROUTING_TABLE_SHAPE_MISMATCH,
    // A 2D routing table's mesh shape can't be a 2D route table's, so its action vectors and trees aren't shown.
    ROUTING_TABLE_SHAPE_INVALID,
    // Chips of one mesh whose 2D action vectors or 1D path table differ from the mesh's first chip's. One per mesh.
    ROUTING_TABLE_MESH_MEMBERS_DIFFER,
};

// How much a finding matters. Written by lower_enum_name.
enum class FindingSeverity : uint8_t {
    // Something decode should have shown is missing or wrong.
    ERROR,
    // Shown, but may mislead.
    WARNING,
    // A fact worth knowing that isn't a problem by itself.
    INFO,
};

// Which stage the finding comes from. Written by lower_enum_name.
enum class FindingOrigin : uint8_t {
    CAPTURE,
    DECODE,
};

struct Finding {
    FindingCode code = FindingCode::ROUTER_NOT_READ;
    // What it's about: a router's path, such as "M0/C7/E0", or a region's, such as "M0/C7/E0/fields/erisc0/edm_status".
    std::vector<std::string> paths;
    // For a person: capture's error text where there is one, else what decode found.
    std::string message;
};

// Each code's severity and origin, so every finding of a code has the same ones.
FindingSeverity get_finding_severity(FindingCode code);
FindingOrigin get_finding_origin(FindingCode code);

// A finding as the decoded file has it: with its code's severity and origin.
struct FindingRecord {
    FindingCode code = FindingCode::ROUTER_NOT_READ;
    FindingSeverity severity{};
    FindingOrigin origin{};
    std::vector<std::string> paths;
    std::string message;
};

// What capture recorded of the router: why it isn't read in full, its rounds' failed reads, and a core mismatch.
std::vector<Finding> find_capture_findings(const RouterCapture& capture);

// The finding for a region at `region_path` (its router's path, then the region's) that's unread for a reason of its
// own. Null when it's unread only because its router is, which the router's own finding says once.
std::optional<Finding> find_region_unread_finding(std::string region_path, const Unread& unread);

// The finding for an enum region whose reads hold a value no enumerator names, with the first such value. Null when
// every value is named, or T isn't an enum. Enums inside structs are shown by their struct's interpreter instead.
template <typename T>
std::optional<Finding> find_unknown_enumerator_finding(std::string_view region_path, const RegionReads<T>& reads);

// The finding for a count register whose count, in any read, is above its channel's `depth` slots. Null when every
// count is in range, or the depth isn't known.
std::optional<Finding> find_stream_count_finding(
    std::string region_path, const RegionReads<uint32_t>& reads, std::optional<uint32_t> depth);

// Each VC's connected-but-not-live and live-but-not-connected directions.
std::vector<Finding> find_direction_findings(
    const std::string& router_path, const std::optional<std::vector<VcDirections>>& directions);

// The record's routers the manifest doesn't have.
std::vector<Finding> find_pairing_findings(const RankCapture& rank_capture);

template <typename T>
std::optional<Finding> find_unknown_enumerator_finding(std::string_view region_path, const RegionReads<T>& reads) {
    // enchantum cannot reflect std::byte, so it has no enumerators to name.
    if constexpr (std::is_enum_v<T> && !std::is_same_v<T, std::byte>) {
        for (const RegionRead<T>& read : reads) {
            for (const T value : read.elements) {
                if (!find_enum_name(value).has_value()) {
                    return Finding{
                        .code = FindingCode::UNKNOWN_ENUMERATOR,
                        .paths = {std::string(region_path)},
                        .message = fmt::format(
                            "{:#x} names no {}",
                            static_cast<std::underlying_type_t<T>>(value),
                            manifest::get_manifest_type_name<T>())};
                }
            }
        }
    }
    return std::nullopt;
}

}  // namespace tt::tt_fabric::decode

namespace tt::tt_fabric::visualizer {

// A finding as { code, severity, origin, paths, message }. Its severity and origin are its code's, looked up while
// writing rather than held, so they can't disagree with the code. Written only: nothing reads a decoded file's
// findings back.
template <>
struct Serializer<decode::Finding> {
    using Wire = decode::FindingRecord;

    static Wire to_wire(const decode::Finding& finding);
};

}  // namespace tt::tt_fabric::visualizer
