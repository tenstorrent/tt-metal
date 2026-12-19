// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <compare>
#include <map>
#include <optional>
#include <set>

#include "domain_protocol.hpp"

namespace tt::tt_fabric::inter_domain_test {

struct SentRecord {
    uint64_t from = 0, via = 0, to = 0;
    auto operator<=>(const SentRecord&) const = default;
};
static_assert(sizeof(SentRecord) == 24 && std::has_unique_object_representations_v<SentRecord>);

using CableFlowSnapshot = std::map<std::pair<uint64_t, uint32_t>, std::vector<uint32_t>>;

// Record the first local (ASIC, channel) snapshot of an epoch. Reject missing or changed ports on re-pairing.
inline void check_idle_cables(std::optional<CableFlowSnapshot>& baseline, CableFlowSnapshot current) {
    if (!baseline) {
        baseline = std::move(current);
        return;
    }
    TT_FATAL(
        baseline->size() == current.size(), "Idle port count changed from {} to {}", baseline->size(), current.size());
    for (const auto& [port, counts] : *baseline) {
        auto it = current.find(port);
        TT_FATAL(it != current.end(), "Missing idle port {} channel {}", port.first, port.second);
        TT_FATAL(it->second == counts, "Idle flow counts changed on {} channel {}", port.first, port.second);
    }
}

// Each aligned 16-word block encodes both endpoints and the session. The unused fields expose the XOR mask.
inline uint32_t pattern(
    const DomainProtocol& protocol, uint32_t domain, uint64_t from, uint64_t to, uint32_t round, uint32_t i) {
    const std::array<uint32_t, 16> identity{
        protocol.sequence,
        protocol.domain == 0 ? protocol.epoch : protocol.peer_epoch,
        protocol.domain == 1 ? protocol.epoch : protocol.peer_epoch,
        round,
        domain,
        static_cast<uint32_t>(from),
        static_cast<uint32_t>(from >> 32),
        static_cast<uint32_t>(to),
        static_cast<uint32_t>(to >> 32)};
    return (domain << 24) ^ identity[i % identity.size()] ^ static_cast<uint32_t>(from * 2654435761u) ^
           static_cast<uint32_t>(to * 0x85EBCA77u) ^ (i * 0x9E3779B9u);
}

// A submission must match one planned transfer, including its landing chip. Order may vary across waves.
inline void check_submissions(const std::set<SentRecord>& planned, ttsl::Span<const SentRecord> submitted) {
    TT_FATAL(planned.size() == submitted.size(), "Planned {} sends, submitted {}", planned.size(), submitted.size());
    TT_FATAL(planned == std::set<SentRecord>(submitted.begin(), submitted.end()), "Submitted sends differ from plan");
}

}  // namespace tt::tt_fabric::inter_domain_test
