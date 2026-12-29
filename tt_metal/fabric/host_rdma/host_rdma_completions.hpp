// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "tt_metal/fabric/host_rdma/host_rdma_client.hpp"

namespace tt::tt_fabric::host_rdma {

// The completion slots a domain hands to the source domains that write into it (HostRdmaService::add_source on every
// chip). OWN_DOMAIN_SLOT is the domain's own.
class CompletionSlots {
public:
    explicit CompletionSlots(DomainId own);

    // The slot of `source`, handed out now if it has none.
    uint32_t assign(DomainId source);
    std::optional<uint32_t> slot_of(DomainId source) const;
    std::optional<DomainId> source_of(uint32_t slot) const;
    // Takes back the slot of `source` once it has left (HostRdmaService::remove_source on every chip).
    std::optional<uint32_t> release(DomainId source);

private:
    std::array<std::optional<DomainId>, MAX_DOMAINS> sources_{};
};

// The sending side of a domain's completions: what this host wrote into each (destination domain, flow), and which
// transfers have landed once the destination's hosts report their counts.
//
// A counter only counts landed writes, not which transfer they belong to, and writes from many source chips land in
// no particular order. So the transfers on a flow complete together, once the destination has counted every write
// this host put on it. Give each transfer its own flow (pick_flow) and it completes as soon as it lands; transfers
// sharing a flow complete when the last of them does.
//
// The destination counts one row per source domain, so this host's flows must be its own: the other hosts of its
// domain write on other flows.
class FlowTracker {
public:
    using TransferId = uint64_t;

    // This host writes on flows [first_flow, first_flow + num_flows).
    explicit FlowTracker(uint32_t first_flow = 0, uint32_t num_flows = FLOWS_PER_DOMAIN);

    // An idle flow into `domain` if there is one, else the one with the fewest outstanding transfers.
    uint32_t pick_flow(DomainId domain) const;
    // Records a transfer of `writes` signalled writes into `domain` on `flow`.
    TransferId submit(DomainId domain, uint32_t flow, uint32_t writes);
    // A host of `domain` has counted `landed` writes from this domain on `flow` on its chips since the slot was handed
    // out. Returns the transfers this completes.
    std::vector<TransferId> on_landed(DomainId domain, uint32_t flow, uint32_t reporter, uint32_t landed);

    size_t outstanding(DomainId domain, uint32_t flow) const;
    // Drops what is tracked for `domain` once it has left.
    void forget(DomainId domain);

private:
    struct Flow {
        uint32_t written = 0;
        uint32_t landed = 0;
        std::map<uint32_t, uint32_t> landed_by_reporter;
        std::deque<TransferId> pending;
    };
    const Flow* find(DomainId domain, uint32_t flow) const;

    uint32_t first_flow_;
    uint32_t num_flows_;
    TransferId next_id_ = 0;
    std::map<std::pair<DomainId, uint32_t>, Flow> flows_;
};

}  // namespace tt::tt_fabric::host_rdma
