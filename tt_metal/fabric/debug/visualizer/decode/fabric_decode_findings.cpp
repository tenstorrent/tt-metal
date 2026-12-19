// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_findings.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <tt_stl/assert.hpp>
#include <tt_stl/overloaded.hpp>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"

namespace tt::tt_fabric::decode {

namespace {

Finding make_finding(FindingCode code, std::string path, std::string message) {
    return Finding{.code = code, .paths = {std::move(path)}, .message = std::move(message)};
}

// The finding for why a router isn't read in full. The capture's reason is one of the router's.
FindingCode get_router_unread_finding_code(UnreadCode code) {
    switch (code) {
        case UnreadCode::NOT_IN_RECORD:
        case UnreadCode::CHIP_MISSING:
        case UnreadCode::CHIP_ARCH_MISMATCH:
        case UnreadCode::CHANNEL_NOT_FOUND:
        case UnreadCode::CORE_NOT_FOUND: return FindingCode::ROUTER_NOT_READ;
        case UnreadCode::L1_READ_FAILED: return FindingCode::L1_READ_FAILED;
        case UnreadCode::REGISTER_READ_FAILED: return FindingCode::REGISTER_READ_FAILED;
        case UnreadCode::REGISTER_NOT_CAPTURED:
        case UnreadCode::OUTSIDE_CAPTURED_L1:
        case UnreadCode::TYPE_LARGER_THAN_ELEMENT: break;
    }
    TT_THROW("Fabric decode: {} is a region's reason, not a router's", visualizer::lower_enum_name(code));
}

// The finding for an unread region, or null when the region is unread only because its router is, which the router's
// own finding says once.
std::optional<FindingCode> find_region_unread_finding_code(UnreadCode code) {
    switch (code) {
        case UnreadCode::REGISTER_NOT_CAPTURED: return FindingCode::REGISTER_NOT_CAPTURED;
        case UnreadCode::OUTSIDE_CAPTURED_L1: return FindingCode::OUTSIDE_CAPTURED_L1;
        case UnreadCode::TYPE_LARGER_THAN_ELEMENT: return FindingCode::TYPE_LARGER_THAN_ELEMENT;
        case UnreadCode::NOT_IN_RECORD:
        case UnreadCode::CHIP_MISSING:
        case UnreadCode::CHIP_ARCH_MISMATCH:
        case UnreadCode::CHANNEL_NOT_FOUND:
        case UnreadCode::CORE_NOT_FOUND:
        case UnreadCode::L1_READ_FAILED:
        case UnreadCode::REGISTER_READ_FAILED: return std::nullopt;
    }
    TT_THROW("Fabric decode: unknown unread code {}", static_cast<int>(code));
}

}  // namespace

std::vector<Finding> find_capture_findings(const RouterCapture& capture) {
    std::vector<Finding> findings;
    const std::string& router_path = capture.get_path();
    if (const std::optional<Unread>& reason = capture.get_unread_reason()) {
        findings.push_back(make_finding(get_router_unread_finding_code(reason->code), router_path, reason->message));
    }
    const capture::RouterRecord* record = capture.find_record();
    if (record == nullptr) {
        return findings;
    }
    for (const capture::RoundRecord& round : record->rounds) {
        for (const capture::ReadRecord& read : round.reads) {
            if (read.error.has_value()) {
                findings.push_back(make_finding(
                    FindingCode::ROUND_READ_FAILED,
                    router_path,
                    fmt::format("round {}, the read at {:#x}: {}", round.round, read.address, *read.error)));
            }
        }
    }
    if (record->target.location == capture::CoreLocation::CORE_MISMATCH) {
        findings.push_back(make_finding(
            FindingCode::CORE_MISMATCH,
            router_path,
            "capture read the manifest's core, though the reader puts the router's channel on another"));
    }
    return findings;
}

std::optional<Finding> find_region_unread_finding(std::string region_path, const Unread& unread) {
    const std::optional<FindingCode> code = find_region_unread_finding_code(unread.code);
    if (!code.has_value()) {
        return std::nullopt;
    }
    return make_finding(*code, std::move(region_path), unread.message);
}

std::optional<Finding> find_stream_count_finding(
    std::string region_path, const RegionReads<uint32_t>& reads, std::optional<uint32_t> depth) {
    for (const RegionRead<uint32_t>& read : reads) {
        const uint32_t count = read.elements.at(0);
        if (!is_stream_count_in_range(count, depth)) {
            return make_finding(
                FindingCode::STREAM_COUNT_OUT_OF_RANGE,
                std::move(region_path),
                fmt::format(
                    "the count reads {} (signed {}), above the channel's {} slots",
                    count,
                    sign_extend_stream_count(count),
                    *depth));
        }
    }
    return std::nullopt;
}

std::vector<Finding> find_direction_findings(
    const std::string& router_path, const std::optional<std::vector<VcDirections>>& directions) {
    std::vector<Finding> findings;
    if (!directions.has_value()) {
        return findings;
    }
    // The directions by name, such as "east, north".
    const auto name_directions = [](const std::vector<eth_chan_directions>& listed) {
        std::vector<std::string> names;
        names.reserve(listed.size());
        for (const eth_chan_directions direction : listed) {
            names.push_back(visualizer::lower_enum_name(direction));
        }
        return fmt::format("{}", fmt::join(names, ", "));
    };
    for (const VcDirections& vc : *directions) {
        if (!vc.connected_not_live.empty()) {
            findings.push_back(make_finding(
                FindingCode::CONNECTED_NOT_LIVE,
                router_path,
                fmt::format(
                    "vc{} is connected to {}, which it never forwards to",
                    vc.vc,
                    name_directions(vc.connected_not_live))));
        }
        if (!vc.live_not_connected.empty()) {
            findings.push_back(make_finding(
                FindingCode::LIVE_NOT_CONNECTED,
                router_path,
                fmt::format(
                    "vc{} forwards to {}, which it has no sibling for",
                    vc.vc,
                    name_directions(vc.live_not_connected))));
        }
    }
    return findings;
}

FindingSeverity get_finding_severity(FindingCode code) {
    switch (code) {
        case FindingCode::ROUTER_NOT_READ:
        case FindingCode::L1_READ_FAILED:
        case FindingCode::REGISTER_READ_FAILED:
        case FindingCode::ROUTER_NOT_IN_MANIFEST:
        case FindingCode::REGISTER_NOT_CAPTURED:
        case FindingCode::OUTSIDE_CAPTURED_L1:
        case FindingCode::TYPE_LARGER_THAN_ELEMENT: return FindingSeverity::ERROR;
        case FindingCode::ROUND_READ_FAILED:
        case FindingCode::CORE_MISMATCH:
        case FindingCode::UNKNOWN_ENUMERATOR:
        case FindingCode::STREAM_COUNT_OUT_OF_RANGE:
        case FindingCode::SLOT_COUNTS_OVER_DEPTH:
        case FindingCode::PROGRESS_LOG_NEXT_SLOT_OUTSIDE_RING:
        case FindingCode::ROUTING_TABLE_COPIES_DIFFER:
        case FindingCode::ROUTING_TABLE_SHAPE_MISMATCH:
        case FindingCode::ROUTING_TABLE_MESH_MEMBERS_DIFFER: return FindingSeverity::WARNING;
        case FindingCode::ROUTING_TABLE_IDENTITY_MISMATCH:
        case FindingCode::ROUTING_TABLE_SHAPE_INVALID: return FindingSeverity::ERROR;
        // Both differences occur legitimately on a correct router (e.g., a corner chip live toward a missing sibling).
        case FindingCode::CONNECTED_NOT_LIVE:
        case FindingCode::LIVE_NOT_CONNECTED:
        case FindingCode::UNCREDITED_AT_PEER_NEGATIVE: return FindingSeverity::INFO;
    }
    TT_THROW("Fabric decode: unknown finding code {}", static_cast<int>(code));
}

FindingOrigin get_finding_origin(FindingCode code) {
    switch (code) {
        case FindingCode::ROUTER_NOT_READ:
        case FindingCode::L1_READ_FAILED:
        case FindingCode::REGISTER_READ_FAILED:
        case FindingCode::ROUND_READ_FAILED:
        case FindingCode::CORE_MISMATCH:
        case FindingCode::ROUTER_NOT_IN_MANIFEST: return FindingOrigin::CAPTURE;
        case FindingCode::REGISTER_NOT_CAPTURED:
        case FindingCode::OUTSIDE_CAPTURED_L1:
        case FindingCode::TYPE_LARGER_THAN_ELEMENT:
        case FindingCode::UNKNOWN_ENUMERATOR:
        case FindingCode::STREAM_COUNT_OUT_OF_RANGE:
        case FindingCode::UNCREDITED_AT_PEER_NEGATIVE:
        case FindingCode::SLOT_COUNTS_OVER_DEPTH:
        case FindingCode::PROGRESS_LOG_NEXT_SLOT_OUTSIDE_RING:
        case FindingCode::CONNECTED_NOT_LIVE:
        case FindingCode::LIVE_NOT_CONNECTED:
        case FindingCode::ROUTING_TABLE_COPIES_DIFFER:
        case FindingCode::ROUTING_TABLE_IDENTITY_MISMATCH:
        case FindingCode::ROUTING_TABLE_SHAPE_MISMATCH:
        case FindingCode::ROUTING_TABLE_SHAPE_INVALID:
        case FindingCode::ROUTING_TABLE_MESH_MEMBERS_DIFFER: return FindingOrigin::DECODE;
    }
    TT_THROW("Fabric decode: unknown finding code {}", static_cast<int>(code));
}

std::vector<Finding> find_pairing_findings(const RankCapture& rank_capture) {
    std::vector<Finding> findings;
    findings.reserve(rank_capture.record_routers_not_in_manifest.size());
    for (const std::string& path : rank_capture.record_routers_not_in_manifest) {
        findings.push_back(make_finding(
            FindingCode::ROUTER_NOT_IN_MANIFEST, path, "the capture record has the router, but the manifest doesn't"));
    }
    return findings;
}

}  // namespace tt::tt_fabric::decode

namespace tt::tt_fabric::visualizer {

Serializer<decode::Finding>::Wire Serializer<decode::Finding>::to_wire(const decode::Finding& finding) {
    return Wire{
        .code = finding.code,
        .severity = decode::get_finding_severity(finding.code),
        .origin = decode::get_finding_origin(finding.code),
        .paths = finding.paths,
        .message = finding.message};
}

}  // namespace tt::tt_fabric::visualizer
